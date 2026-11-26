"""Directional clean/backdoor derivatives in *effective* LoRA weight coordinates.

The evaluated path is X(u)=X(0)+u*dX and head(u)=head(0)+u*dhead.
The LoRA factors remain fixed. Forward hooks add the ambient matrix perturbation
after each LoRA layer, avoiding the factor-space Hessian and allowing directions
whose rank exceeds the adapter rank. Evaluation is deterministic (model.eval()).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..fl.types import AdapterDict


@dataclass(frozen=True)
class EffectiveDirection:
    adapters: dict[str, torch.Tensor]
    head: dict[str, torch.Tensor]

    @classmethod
    def between(cls, before: AdapterDict, after: AdapterDict,
                head_before: Mapping[str, torch.Tensor],
                head_after: Mapping[str, torch.Tensor]) -> "EffectiveDirection":
        if before.keys() != after.keys() or head_before.keys() != head_after.keys():
            raise ValueError("effective parameter names differ")
        return cls(
            {name: after[name].delta_w().detach() - state.delta_w().detach()
             for name, state in before.items()},
            {name: head_after[name].detach() - value.detach()
             for name, value in head_before.items()},
        )

    def scaled(self, amount: float) -> "EffectiveDirection":
        return EffectiveDirection(
            {name: amount * value for name, value in self.adapters.items()},
            {name: amount * value for name, value in self.head.items()},
        )


@contextmanager
def _effective_hooks(model, direction: EffectiveDirection, multiplier: torch.Tensor):
    layers = model._lora_layers()
    if layers.keys() != direction.adapters.keys():
        raise ValueError("direction adapter names differ from model")
    handles = []
    try:
        for name, layer in layers.items():
            delta = direction.adapters[name].to(layer.lora_A[model.adapter_name].weight.device)
            expected_shape = (layer.lora_B[model.adapter_name].weight.shape[0],
                              layer.lora_A[model.adapter_name].weight.shape[1])
            if delta.shape != expected_shape:
                raise ValueError(f"effective direction shape differs at {name}")

            def hook(_module, args, output, *, _delta=delta):
                if not isinstance(output, torch.Tensor):
                    raise TypeError("WP1 effective hook expects a tensor LoRA output")
                x = args[0]
                change = F.linear(x.to(dtype=_delta.dtype), multiplier * _delta)
                return output + change.to(dtype=output.dtype)

            handles.append(layer.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


class EffectiveSpaceLoss:
    """Fixed empirical cross-entropy on a prebatched text or image diagnostic set.

    ``forward_kwargs`` are tensors accepted by the PEFT-wrapped model. The caller
    constructs triggered examples and attacker target labels before creating this
    object. Thus the same implementation handles clean and backdoor losses.
    """

    def __init__(self, model, forward_kwargs: Mapping[str, torch.Tensor],
                 labels: torch.Tensor, *, batch_size: int = 32):
        if batch_size < 1 or labels.ndim != 1 or labels.numel() < 1:
            raise ValueError("need nonempty labels and positive batch size")
        if any(len(value) != len(labels) for value in forward_kwargs.values()):
            raise ValueError("diagnostic input and label counts differ")
        self.model = model
        self.forward_kwargs = dict(forward_kwargs)
        self.labels = labels.long()
        self.batch_size = batch_size
        self.head = model.get_head_state()
        self.adapters = model.get_adapters()

    def loss_at(self, direction: EffectiveDirection, multiplier: torch.Tensor | float) -> torch.Tensor:
        if direction.head.keys() != self.head.keys():
            raise ValueError("direction head names differ from model")
        device = next(self.model.model.parameters()).device
        u = torch.as_tensor(multiplier, device=device, dtype=torch.float32)
        overrides = {
            name: value.to(device=device) + u * direction.head[name].to(device=device)
            for name, value in self.head.items()
        }
        was_training = self.model.model.training
        self.model.model.eval()
        total = None
        try:
            # Fused flash/efficient attention often lacks a second backward.
            # The math kernel is required for the HVP, including on CPU.
            with (torch.autocast(
                    device_type=device.type,
                    dtype=self.model.amp_dtype or torch.bfloat16,
                    enabled=self.model.amp_dtype is not None,
                  ), sdpa_kernel([SDPBackend.MATH]),
                  _effective_hooks(self.model, direction, u)):
                for start in range(0, len(self.labels), self.batch_size):
                    stop = min(start + self.batch_size, len(self.labels))
                    kwargs = {k: v[start:stop].to(device=device) for k, v in self.forward_kwargs.items()}
                    result = functional_call(self.model.model, overrides, (), kwargs, strict=False)
                    logits = result.logits if hasattr(result, "logits") else result
                    labels = self.labels[start:stop].to(device=device)
                    piece = F.cross_entropy(logits.float(), labels, reduction="sum")
                    total = piece if total is None else total + piece
            return total / len(self.labels)
        finally:
            self.model.model.train(was_training)

    def directional_terms(self, direction: EffectiveDirection) -> dict[str, float]:
        device = next(self.model.model.parameters()).device
        u = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
        loss = self.loss_at(direction, u)
        first = torch.autograd.grad(loss, u, create_graph=True)[0]
        second = torch.autograd.grad(first, u)[0]
        return {"loss": float(loss.detach()), "linear": float(first.detach()),
                "quadratic": 0.5 * float(second.detach())}

    def residual_curve(self, direction: EffectiveDirection,
                       steps=(0.0, 0.125, 0.25, 0.5, 1.0)) -> list[dict[str, float]]:
        terms = self.directional_terms(direction)
        records = []
        for amount in steps:
            actual = float(self.loss_at(direction, amount).detach()) - terms["loss"]
            predicted = amount * terms["linear"] + amount**2 * terms["quadratic"]
            records.append({"step": float(amount), "actual": actual,
                            "first_order": amount * terms["linear"],
                            "second_order": predicted, "residual": actual - predicted})
        return records


def decompose_forks(probe: EffectiveSpaceLoss,
                    directions: list[EffectiveDirection]) -> dict[str, float]:
    """Denominator-M empirical covariance decomposition using directional HVPs."""
    if not directions:
        raise ValueError("need at least one conditional fork")
    names = directions[0]
    if any(d.adapters.keys() != names.adapters.keys() or d.head.keys() != names.head.keys()
           for d in directions):
        raise ValueError("fork coordinate sets differ")
    m = len(directions)
    mean = EffectiveDirection(
        {name: sum(d.adapters[name] for d in directions) / m for name in names.adapters},
        {name: sum(d.head[name] for d in directions) / m for name in names.head},
    )
    mean_terms = probe.directional_terms(mean)
    per_fork = []
    for index, direction in enumerate(directions):
        terms = probe.directional_terms(direction)
        actual_change = float(probe.loss_at(direction, 1.0).detach()) - terms["loss"]
        prediction = terms["linear"] + terms["quadratic"]
        per_fork.append({"fork": index, "linear": terms["linear"],
                         "quadratic": terms["quadratic"], "prediction": prediction,
                         "observed_change": actual_change,
                         "residual": actual_change - prediction})
    fork_quadratics = [record["quadratic"] for record in per_fork]
    covariance = sum(fork_quadratics) / m - mean_terms["quadratic"]
    actual = sum(record["observed_change"] for record in per_fork) / m
    quadratic = mean_terms["linear"] + mean_terms["quadratic"] + covariance
    return {"drift": mean_terms["linear"], "mean_curvature": mean_terms["quadratic"],
            "covariance_curvature": covariance, "quadratic_prediction": quadratic,
            "observed_change": actual, "residual": actual - quadratic,
            "fork_count": m, "per_fork": per_fork}
