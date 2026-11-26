"""EuroSAT patch poisoning with Neurotoxin's transmitted-update projection."""

from __future__ import annotations

from dataclasses import dataclass

from ..fl.types import ClientUpdate
from .base import ATTACKS, AttackContext
from .image_patch_backdoor import ImagePatchBackdoorAttack, ImagePatchConfig
from .neurotoxin import NeurotoxinAttack


@dataclass
class ImageNeurotoxinConfig(ImagePatchConfig):
    name: str = "image_neurotoxin"
    # Round zero is poisoned but has no previous broadcast to build a mask from.
    attack_start_round: int = 0
    mask_fraction: float = 0.1


@ATTACKS.register("image_neurotoxin")
class ImageNeurotoxinAttack(ImagePatchBackdoorAttack):
    HOOKS = frozenset({"poison_images", "transform_update"})
    SEES = NeurotoxinAttack.SEES

    def __init__(self, config: ImageNeurotoxinConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.mask_fraction < 1.0:
            raise ValueError("mask_fraction must be in [0, 1)")
        self.cfg = config

    def transform_update(self, update: ClientUpdate, ctx: AttackContext) -> ClientUpdate:
        # This method depends only on is_active and cfg.mask_fraction, so the text and
        # image versions use exactly the same coordinate-selection implementation.
        return NeurotoxinAttack.transform_update(self, update, ctx)
