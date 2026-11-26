"""X4 trigger poisoning with a clean-shadow effective-update constraint.

The reference is trained on the malicious client's own unpoisoned shard from
the same broadcast. Geometry is measured on A@B - A_global@B_global, not on
gauge-dependent raw LoRA factors. No other client's upload is an input.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..fl.types import AdapterState, ClientUpdate
from .base import ATTACKS, CleanUpdateReference
from .x4_backdoor import X4BackdoorAttack, X4Config


@dataclass
class MimicryConfig(X4Config):
    name: str = "mimicry_backdoor"
    reference_weight: float = 0.25
    norm_weight: float = 1.0
    angle_weight: float = 1.0
    head_weight: float = 0.25
    max_reference_distance: float = 0.8
    norm_tolerance: float = 0.2
    max_angular_distance: float = 0.25  # arccos(cosine) / pi
    max_head_reference_distance: float = 0.8


def _factors(state: AdapterState | tuple[torch.Tensor, torch.Tensor]):
    return (state.A, state.B) if isinstance(state, AdapterState) else state


def _effective_inner(left, right, device: torch.device) -> torch.Tensor:
    """Differentiable <A B, C D> without materializing a dense dW."""
    a, b = _factors(left)
    c, d = _factors(right)
    a, b, c, d = (value.to(device=device, dtype=torch.float64) for value in (a, b, c, d))
    return ((a.T @ c) * (b @ d.T)).sum()


def _geometry(
    adapters: dict,
    reference: CleanUpdateReference,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    names = set(reference.broadcast_adapters)
    if set(adapters) != names or set(reference.clean_adapters) != names or not names:
        raise ValueError("mimicry reference and live adapter layers differ")
    first = _factors(adapters[next(iter(adapters))])[0]
    device = first.device
    local_sq = torch.zeros((), device=first.device, dtype=torch.float64)
    ref_sq = torch.zeros_like(local_sq)
    cross = torch.zeros_like(local_sq)
    between_sq = torch.zeros_like(local_sq)
    for name in sorted(names):
        local = adapters[name]
        clean = reference.clean_adapters[name]
        broadcast = reference.broadcast_adapters[name]
        ll = _effective_inner(local, local, device)
        rr = _effective_inner(clean, clean, device)
        gg = _effective_inner(broadcast, broadcast, device)
        lr = _effective_inner(local, clean, device)
        lg = _effective_inner(local, broadcast, device)
        rg = _effective_inner(clean, broadcast, device)
        local_sq = local_sq + ll + gg - 2 * lg
        ref_sq = ref_sq + rr + gg - 2 * rg
        cross = cross + lr - lg - rg + gg
        between_sq = between_sq + ll + rr - 2 * lr
    return local_sq.clamp_min(0), ref_sq.clamp_min(0), cross, between_sq.clamp_min(0)


def _head_distance_ratio(
    live: dict[str, torch.Tensor],
    reference: CleanUpdateReference,
) -> torch.Tensor | None:
    if reference.broadcast_head is None and reference.clean_head is None and not live:
        return None
    if (
        reference.broadcast_head is None
        or reference.clean_head is None
        or set(live) != set(reference.broadcast_head)
        or set(live) != set(reference.clean_head)
    ):
        raise ValueError("mimicry reference and live classifier heads differ")
    if not live:
        return None
    first = next(iter(live.values()))
    distance_sq = torch.zeros((), device=first.device, dtype=torch.float64)
    reference_sq = torch.zeros_like(distance_sq)
    for name in sorted(live):
        local = live[name].to(dtype=torch.float64)
        clean = reference.clean_head[name].to(device=first.device, dtype=torch.float64)
        broadcast = reference.broadcast_head[name].to(device=first.device, dtype=torch.float64)
        distance_sq = distance_sq + (local - clean).square().sum()
        reference_sq = reference_sq + (clean - broadcast).square().sum()
    return (distance_sq / reference_sq.clamp_min(1e-12)).sqrt()


@ATTACKS.register("mimicry_backdoor")
class MimicryBackdoorAttack(X4BackdoorAttack):
    HOOKS = frozenset({"poison_dataset", "loss_penalty"})
    SEES = frozenset()

    def __init__(self, config: MimicryConfig) -> None:
        super().__init__(config)
        for name in (
            "reference_weight",
            "norm_weight",
            "angle_weight",
            "head_weight",
            "max_reference_distance",
            "norm_tolerance",
            "max_head_reference_distance",
        ):
            if not math.isfinite(getattr(config, name)) or getattr(config, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < config.max_angular_distance <= 0.5:
            raise ValueError("max_angular_distance must be in (0, 0.5]")
        self.cfg: MimicryConfig = config

    def needs_clean_reference(self, client_id: int, round_idx: int) -> bool:
        return self.is_active(client_id, round_idx)

    def loss_penalty(
        self,
        model,
        client_id: int,
        round_idx: int,
        reference: CleanUpdateReference | None = None,
    ) -> torch.Tensor | float:
        if not self.is_active(client_id, round_idx):
            return 0.0
        if reference is None:
            raise ValueError("active mimicry training requires a clean-shadow reference")
        local_sq, ref_sq, cross, between_sq = _geometry(model.live_adapters(), reference)
        if float(ref_sq.detach()) <= 1e-12:
            raise ValueError("clean-shadow effective update is too small for an angle")
        # A smooth denominator prevents a singular cosine gradient when local
        # training starts at the broadcast (zero effective displacement).
        local_norm = (local_sq + 0.05 * ref_sq).sqrt()
        ref_norm = ref_sq.sqrt()
        reference_ratio = (between_sq + 1e-12).sqrt() / ref_norm
        reference_excess = torch.relu(reference_ratio - self.cfg.max_reference_distance)
        log_ratio = torch.log(local_norm / ref_norm)
        norm_excess = torch.relu(log_ratio.abs() - math.log1p(self.cfg.norm_tolerance))
        cosine = (cross / (local_norm * ref_norm)).clamp(-1.0, 1.0)
        angle_excess = torch.relu(math.cos(math.pi * self.cfg.max_angular_distance) - cosine)
        penalty = (
            self.cfg.reference_weight * reference_excess.square()
            + self.cfg.norm_weight * norm_excess.square()
            + self.cfg.angle_weight * angle_excess.square()
        )
        if self.cfg.head_weight:
            head_ratio = _head_distance_ratio(model.live_head_state(), reference)
            if head_ratio is not None:
                penalty = (
                    penalty
                    + self.cfg.head_weight
                    * torch.relu(head_ratio - self.cfg.max_head_reference_distance).square()
                )
        return penalty

    def reference_diagnostics(
        self,
        update: ClientUpdate,
        reference: CleanUpdateReference,
    ) -> dict:
        with torch.no_grad():
            local_sq, ref_sq, cross, between_sq = _geometry(update.adapters, reference)
            local_norm = local_sq.sqrt()
            ref_norm = ref_sq.sqrt().clamp_min(1e-12)
            cosine = (cross / (local_norm.clamp_min(1e-12) * ref_norm)).clamp(-1, 1)
            result = {
                "mimicry_effective_norm_ratio": float(local_norm / ref_norm),
                "mimicry_angular_distance_to_clean": float(torch.arccos(cosine) / math.pi),
                "mimicry_relative_distance_to_clean": float(between_sq.sqrt() / ref_norm),
            }
            if update.head_state is not None:
                head_ratio = _head_distance_ratio(update.head_state, reference)
                if head_ratio is not None:
                    result["mimicry_head_distance_ratio"] = float(head_ratio)
            return result
