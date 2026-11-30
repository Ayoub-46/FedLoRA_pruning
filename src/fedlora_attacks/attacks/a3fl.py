"""Image A3FL adapted to trainable LoRA parameters and optional classifier heads.

Independently implements Eq. 3 / Algorithm 1 of Zhang et al., NeurIPS 2023:
See README.md's A3FL section for the paper and implementation references.

A persistent trigger attacks both the broadcast model and a private surrogate
that learns original labels on triggered inputs. The surrogate shares the frozen
backbone and uses private trainable tensors and buffers. Its weights never upload.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

from .base import ATTACKS
from .image_patch_backdoor import ImagePatchBackdoorAttack, ImagePatchConfig


@dataclass
class ImageA3FLConfig(ImagePatchConfig):
    name: str = "image_a3fl"
    poison_fraction: float = 0.25
    patch_value: float = 0.5
    patch_location: str = "top_left"
    patch_offset: int = 2
    outer_steps: int = 200
    trigger_steps: int = 1
    trigger_lr: float = 0.01
    trigger_min: float = -2.0
    trigger_max: float = 2.0
    batch_size: int = 64
    surrogate_steps: int = 1
    surrogate_lr: float = 0.01
    surrogate_momentum: float = 0.9
    surrogate_weight_decay: float = 5e-4
    surrogate_max_grad_norm: float | None = 1.0
    lambda_scale: float = 0.01
    adaptive_weighting: bool = True


def parameter_cosine(reference, surrogate) -> float:
    """Cosine over the trainable parameter vector, without concatenating tensors."""
    dot, left, right = 0.0, 0.0, 0.0
    for name, value in reference.items():
        a, b = value.detach().double(), surrogate[name].detach().double()
        dot += float((a * b).sum())
        left += float(a.square().sum())
        right += float(b.square().sum())
    denominator = math.sqrt(left) * math.sqrt(right)
    return max(-1.0, min(1.0, dot / denominator)) if denominator else 0.0


@ATTACKS.register("image_a3fl")
class ImageA3FLAttack(ImagePatchBackdoorAttack):
    HOOKS = frozenset({"prepare_round", "poison_images"})
    SEES = frozenset({"global_adapters", "global_head", "client_id", "round_idx"})

    def __init__(self, config: ImageA3FLConfig):
        super().__init__(config)
        if config.patch_location not in ("top_left", "bottom_right") or config.patch_offset < 0:
            raise ValueError("Invalid A3FL patch location or offset")
        if any(value < 1 for value in (
            config.outer_steps, config.trigger_steps, config.surrogate_steps, config.batch_size,
        )):
            raise ValueError("A3FL optimization steps and batch_size must be positive")
        for name in ("trigger_lr", "surrogate_lr"):
            value = getattr(config, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (not all(math.isfinite(x) for x in (config.trigger_min, config.trigger_max))
                or not config.trigger_min <= config.patch_value <= config.trigger_max
                or config.trigger_min >= config.trigger_max):
            raise ValueError("Invalid A3FL trigger bounds or initialization")
        if (not math.isfinite(config.lambda_scale) or config.lambda_scale < 0
                or not math.isfinite(config.surrogate_weight_decay)
                or config.surrogate_weight_decay < 0
                or not 0 <= config.surrogate_momentum < 1):
            raise ValueError("Invalid A3FL adaptation weight or surrogate optimizer settings")
        if (config.surrogate_max_grad_norm is not None
                and (not math.isfinite(config.surrogate_max_grad_norm)
                     or config.surrogate_max_grad_norm <= 0)):
            raise ValueError("surrogate_max_grad_norm must be positive and finite, or None")
        self.cfg = config
        self.patch = torch.full((3, config.patch_size, config.patch_size), config.patch_value)
        self.prepared_round = -1
        self.diagnostics = {}

    def _region(self, shape):
        if len(shape) not in (3, 4) or shape[-3] != 3:
            raise ValueError("A3FL needs RGB image tensors")
        height, width = shape[-2:]
        size, offset = self.cfg.patch_size, self.cfg.patch_offset
        if size + offset > min(height, width):
            raise ValueError("A3FL patch and offset exceed image dimensions")
        row, col = ((offset, offset) if self.cfg.patch_location == "top_left"
                    else (height - offset - size, width - offset - size))
        return slice(row, row + size), slice(col, col + size)

    def stamp_tensor(self, pixels, patch):
        rows, cols = self._region(pixels.shape)
        result = pixels.clone()
        result[..., rows, cols] = patch.to(device=pixels.device, dtype=pixels.dtype)
        return result

    def apply_image_trigger(self, pixels):
        result = np.array(pixels, dtype=np.float32, copy=True)
        rows, cols = self._region(result.shape)
        result[..., rows, cols] = self.patch.numpy()
        return result

    def _poison_candidates(self, labels):
        # The paper's poison fraction applies to the entire local dataset.
        return list(range(len(labels)))

    def poison_images(self, images, labels, client_id, round_idx, rng):
        if (self.is_active(client_id, round_idx) and self.cfg.poison_fraction
                and self.prepared_round != round_idx):
            raise RuntimeError("A3FL requires round preparation before local training")
        return super().poison_images(images, labels, client_id, round_idx, rng)

    @staticmethod
    def _surrogate_logits(model, pixels, parameters, buffers):
        dtype = getattr(model, "amp_dtype", None)
        with torch.autocast(device_type=pixels.device.type, dtype=dtype or torch.bfloat16,
                            enabled=dtype is not None):
            return functional_call(model.model, (parameters, buffers), (),
                                   kwargs={"pixel_values": pixels}).float()

    def prepare_round(self, model, images, labels, client_id, round_idx, device, rng):
        if (not self.is_active(client_id, round_idx) or not self.cfg.poison_fraction
                or self.prepared_round == round_idx):
            return
        if images is None or not labels or len(images) != len(labels):
            raise ValueError("A3FL preparation needs a nonempty private image shard")
        self._region(images.take([0]).shape)
        parameters = dict(model.model.named_parameters())
        reference = {name: p for name, p in parameters.items() if p.requires_grad}
        if not reference:
            raise ValueError("A3FL needs trainable model parameters for surrogate unlearning")
        surrogate = {name: torch.nn.Parameter(p.detach().clone()) for name, p in reference.items()}
        buffers = {name: b.detach().clone() for name, b in model.model.named_buffers()}
        modes = [(module, module.training) for module in model.model.modules()]
        flags = [(p, p.requires_grad) for p in parameters.values()]
        optimizer = torch.optim.SGD(
            surrogate.values(), lr=self.cfg.surrogate_lr, momentum=self.cfg.surrogate_momentum,
            weight_decay=self.cfg.surrogate_weight_decay,
        )
        patch = self.patch.to(device=device).clone()
        current_loss = robust_loss = unlearning_loss = weight = 0.0
        max_grad_norm, clipped_steps = 0.0, 0
        try:
            model.model.eval()
            for p, _ in flags:
                p.requires_grad_(False)
            for outer_step in range(self.cfg.outer_steps):
                rows = rng.choice(len(labels), size=self.cfg.batch_size,
                                  replace=len(labels) < self.cfg.batch_size)
                pixels = torch.as_tensor(images.take(rows), dtype=torch.float32, device=device)
                original = torch.tensor([labels[int(i)] for i in rows], device=device)
                targets = torch.full_like(original, self.target_label)
                weight = self.cfg.lambda_scale * (
                    parameter_cosine(reference, surrogate) if self.cfg.adaptive_weighting else 1.0
                )
                for _ in range(self.cfg.trigger_steps):
                    patch.requires_grad_(True)
                    stamped = self.stamp_tensor(pixels, patch)
                    natural = F.cross_entropy(model.image_logits(stamped, device).float(), targets)
                    adversarial = F.cross_entropy(
                        self._surrogate_logits(model, stamped, surrogate, buffers), targets,
                    )
                    objective = natural + weight * adversarial
                    (gradient,) = torch.autograd.grad(objective, patch)
                    if not torch.isfinite(objective) or not torch.isfinite(gradient).all():
                        raise FloatingPointError(
                            f"Nonfinite A3FL trigger objective or gradient at round {round_idx}, "
                            f"outer step {outer_step}: current_loss={float(natural.detach())}, "
                            f"surrogate_loss={float(adversarial.detach())}, weight={weight}, "
                            f"gradient_finite={bool(torch.isfinite(gradient).all())}"
                        )
                    patch = (patch.detach() - self.cfg.trigger_lr * gradient.sign()).clamp(
                        self.cfg.trigger_min, self.cfg.trigger_max,
                    )
                    current_loss, robust_loss = float(natural.detach()), float(adversarial.detach())
                for _ in range(self.cfg.surrogate_steps):
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(self._surrogate_logits(
                        model, self.stamp_tensor(pixels, patch), surrogate, buffers,
                    ), original)
                    gradients = torch.autograd.grad(
                        loss, tuple(surrogate.values()), allow_unused=True,
                    )
                    if (not torch.isfinite(loss) or any(
                        g is not None and not torch.isfinite(g).all() for g in gradients
                    )):
                        raise FloatingPointError("Nonfinite A3FL surrogate objective or gradient")
                    for parameter, gradient in zip(surrogate.values(), gradients, strict=True):
                        parameter.grad = gradient
                    # Bound private SGD updates before momentum can amplify them.
                    # Accumulate the norm in FP64 so large finite gradients do not
                    # overflow merely while measuring their norm in FP32.
                    norms = [torch.linalg.vector_norm(g.detach().double())
                             for g in gradients if g is not None]
                    grad_norm = float(torch.linalg.vector_norm(torch.stack(norms))) if norms else 0.0
                    if not math.isfinite(grad_norm):
                        raise FloatingPointError("Nonfinite A3FL surrogate gradient norm")
                    max_grad_norm = max(max_grad_norm, grad_norm)
                    limit = self.cfg.surrogate_max_grad_norm
                    if limit is not None and grad_norm > limit:
                        scale = limit / (grad_norm + 1e-12)
                        for parameter in surrogate.values():
                            if parameter.grad is not None:
                                parameter.grad.mul_(scale)
                        clipped_steps += 1
                    optimizer.step()
                    if any(not torch.isfinite(p).all() for p in surrogate.values()):
                        raise FloatingPointError("Nonfinite A3FL surrogate parameters")
                    unlearning_loss = float(loss.detach())
            self.patch = patch.detach().cpu().contiguous()
            self.prepared_round = round_idx
            self.diagnostics = {
                "a3fl_prepared_round": round_idx, "a3fl_source_client": int(client_id),
                "a3fl_current_target_loss": current_loss, "a3fl_surrogate_target_loss": robust_loss,
                "a3fl_unlearning_loss": unlearning_loss, "a3fl_adaptation_weight": weight,
                "a3fl_trigger_steps": self.cfg.outer_steps * self.cfg.trigger_steps,
                "a3fl_surrogate_steps": self.cfg.outer_steps * self.cfg.surrogate_steps,
                "a3fl_surrogate_parameter_count": sum(p.numel() for p in surrogate.values()),
                "a3fl_surrogate_max_unclipped_grad_norm": max_grad_norm,
                "a3fl_surrogate_grad_norm_limit": self.cfg.surrogate_max_grad_norm,
                "a3fl_surrogate_clipped_steps": clipped_steps,
            }
        finally:
            for p, flag in flags:
                p.requires_grad_(flag)
            for module, training in modes:
                module.training = training

    def batch_diagnostics(self, client_id, round_idx):
        if not self.is_malicious(client_id):
            return {}
        return {
            **self.diagnostics,
            "a3fl_trigger_sha256": hashlib.sha256(self.patch.numpy().tobytes()).hexdigest(),
            "a3fl_trigger_min": float(self.patch.min()),
            "a3fl_trigger_max": float(self.patch.max()),
        }

    def state_dict(self):
        return {
            "format_version": 1, "patch": self.patch.clone(),
            "target_label": self.target_label, "patch_location": self.cfg.patch_location,
            "patch_offset": self.cfg.patch_offset, "prepared_round": self.prepared_round,
            "diagnostics": dict(self.diagnostics),
        }

    def load_state_dict(self, state):
        if (state.get("format_version") != 1 or state.get("target_label") != self.target_label
                or state.get("patch_location") != self.cfg.patch_location
                or state.get("patch_offset") != self.cfg.patch_offset):
            raise ValueError("A3FL checkpoint state does not match the attack configuration")
        patch = state["patch"]
        if (not isinstance(patch, torch.Tensor) or patch.shape != self.patch.shape
                or not torch.isfinite(patch).all()
                or (patch < self.cfg.trigger_min).any() or (patch > self.cfg.trigger_max).any()):
            raise ValueError("Invalid A3FL checkpoint trigger")
        self.patch = patch.detach().cpu().float().contiguous().clone()
        self.prepared_round = int(state["prepared_round"])
        self.diagnostics = dict(state["diagnostics"])
