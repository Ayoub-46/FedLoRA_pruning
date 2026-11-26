"""EuroSAT patch poisoning with an own-shard clean-shadow geometry penalty."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..fl.types import ClientUpdate
from .base import ATTACKS, CleanUpdateReference
from .image_patch_backdoor import ImagePatchBackdoorAttack, ImagePatchConfig
from .mimicry_backdoor import MimicryBackdoorAttack


@dataclass
class ImageMimicryConfig(ImagePatchConfig):
    name: str = "image_mimicry_backdoor"
    reference_weight: float = 0.25
    norm_weight: float = 1.0
    angle_weight: float = 1.0
    head_weight: float = 0.25
    max_reference_distance: float = 0.8
    norm_tolerance: float = 0.2
    max_angular_distance: float = 0.25
    max_head_reference_distance: float = 0.8


@ATTACKS.register("image_mimicry_backdoor")
class ImageMimicryBackdoorAttack(ImagePatchBackdoorAttack):
    HOOKS = frozenset({"poison_images", "loss_penalty"})
    SEES = frozenset()

    def __init__(self, config: ImageMimicryConfig) -> None:
        super().__init__(config)
        for name in (
            "reference_weight", "norm_weight", "angle_weight", "head_weight",
            "max_reference_distance", "norm_tolerance", "max_head_reference_distance",
        ):
            if not math.isfinite(getattr(config, name)) or getattr(config, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 < config.max_angular_distance <= 0.5:
            raise ValueError("max_angular_distance must be in (0, 0.5]")
        self.cfg = config

    def needs_clean_reference(self, client_id: int, round_idx: int) -> bool:
        return MimicryBackdoorAttack.needs_clean_reference(self, client_id, round_idx)

    def loss_penalty(
        self, model, client_id: int, round_idx: int,
        reference: CleanUpdateReference | None = None,
    ) -> torch.Tensor | float:
        return MimicryBackdoorAttack.loss_penalty(
            self, model, client_id, round_idx, reference
        )

    def reference_diagnostics(
        self, update: ClientUpdate, reference: CleanUpdateReference,
    ) -> dict:
        return MimicryBackdoorAttack.reference_diagnostics(self, update, reference)
