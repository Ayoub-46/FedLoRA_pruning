"""Neurotoxin-style projection of a poisoned LoRA client update.

The previous change in broadcast parameters estimates coordinates benign clients
will update again. Project the locally trained update onto the complementary
coordinates. The mask acts on transmitted LoRA factors and the classification head,
so the result remains representable at the configured LoRA rank. This is a
post-training projection, rather than the paper's per-optimizer-step gradient mask.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..fl.types import AdapterState, ClientUpdate
from .base import ATTACKS, AttackContext
from .x4_backdoor import X4BackdoorAttack, X4Config


@dataclass
class NeurotoxinConfig(X4Config):
    name: str = "neurotoxin"
    attack_start_round: int = 1
    # Fraction of the most changed coordinates in the previous global update to suppress.
    mask_fraction: float = 0.1


@ATTACKS.register("neurotoxin")
class NeurotoxinAttack(X4BackdoorAttack):
    HOOKS = frozenset({"poison_dataset", "transform_update"})
    SEES = frozenset(
        {
            "round_idx",
            "client_id",
            "global_adapters",
            "previous_global_adapters",
            "global_head",
            "previous_global_head",
        }
    )

    def __init__(self, config: NeurotoxinConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.mask_fraction < 1.0:
            raise ValueError("mask_fraction must be in [0, 1)")
        self.cfg: NeurotoxinConfig = config

    def transform_update(self, update: ClientUpdate, ctx: AttackContext) -> ClientUpdate:
        if not self.is_active(ctx.client_id, ctx.round_idx):
            return update
        previous = ctx.previous_global_adapters
        if previous is None:
            # No estimate exists at round zero or at the first round after a checkpoint
            # resume. Report the unprojected warmup explicitly in the round record.
            update.metadata["neurotoxin_mask_status"] = "unavailable"
            return update

        if (
            update.adapters.keys() != ctx.global_adapters.keys()
            or previous.keys() != ctx.global_adapters.keys()
        ):
            raise ValueError("Neurotoxin adapter keys differ between local and broadcast states")
        if (ctx.global_head is None) != (update.head_state is None):
            raise ValueError("Neurotoxin head presence differs between local and broadcast states")
        if ctx.global_head is not None and (
            ctx.previous_global_head is None
            or ctx.global_head.keys() != ctx.previous_global_head.keys()
            or ctx.global_head.keys() != update.head_state.keys()
        ):
            raise ValueError("Neurotoxin head keys differ between local and broadcast states")

        # One global top-k over every transmitted parameter coordinate. Ordering is
        # stable across clients and independent of dictionary insertion order.
        triples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for name in sorted(ctx.global_adapters):
            local = update.adapters[name]
            current = ctx.global_adapters[name]
            old = previous[name]
            triples.extend(((local.A, current.A, old.A), (local.B, current.B, old.B)))
        if ctx.global_head is not None:
            for name in sorted(ctx.global_head):
                triples.append(
                    (update.head_state[name], ctx.global_head[name], ctx.previous_global_head[name])
                )
        for local, current, old in triples:
            if local.shape != current.shape or old.shape != current.shape:
                raise ValueError(
                    "Neurotoxin parameter shapes differ between local and broadcast states"
                )

        magnitudes = torch.cat(
            [
                (current.detach() - old.detach().to(current.device))
                .abs()
                .reshape(-1)
                .to(device="cpu", dtype=torch.float64)
                for _, current, old in triples
            ]
        )
        if not torch.isfinite(magnitudes).all():
            raise ValueError("Neurotoxin reference update has non-finite coordinates")
        excluded = math.ceil(self.cfg.mask_fraction * magnitudes.numel())
        keep = torch.ones(magnitudes.numel(), dtype=torch.bool)
        if excluded:
            keep[torch.topk(magnitudes, excluded, largest=True, sorted=False).indices] = False

        projected: list[torch.Tensor] = []
        offset = 0
        for local, current, _ in triples:
            coordinate_mask = keep[offset : offset + current.numel()].reshape(current.shape)
            projected.append(torch.where(coordinate_mask.to(device=current.device), local, current))
            offset += current.numel()

        cursor = 0
        projected_by_name = {}
        for name in sorted(ctx.global_adapters):
            projected_by_name[name] = AdapterState(projected[cursor], projected[cursor + 1])
            cursor += 2
        # The aggregator requires the same layer insertion order for all clients.
        # Sorting is only for deterministic mask selection, not the upload schema.
        adapters = {name: projected_by_name[name] for name in update.adapters}
        head = None
        if ctx.global_head is not None:
            projected_head = {
                name: projected[cursor + i] for i, name in enumerate(sorted(ctx.global_head))
            }
            head = {name: projected_head[name] for name in update.head_state}
        metadata = dict(update.metadata)
        metadata.update(
            {
                "neurotoxin_mask_status": "applied",
                "neurotoxin_mask_fraction": self.cfg.mask_fraction,
                "neurotoxin_masked_coordinates": excluded,
                "neurotoxin_total_coordinates": magnitudes.numel(),
            }
        )
        return ClientUpdate(update.client_id, adapters, update.num_examples, head, metadata)
