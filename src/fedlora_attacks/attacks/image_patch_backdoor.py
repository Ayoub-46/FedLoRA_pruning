"""A deterministic patch backdoor on preprocessed image tensors.

The trigger is a square in the bottom-right corner of CLIP-normalized pixel space.
Its value and size are part of the attack config and are applied identically during
training and held-out evaluation. Replacement keeps the client shard size fixed.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .base import ATTACKS, AttackConfig, BaseAttack


@dataclass
class ImagePatchConfig(AttackConfig):
    name: str = "image_patch_backdoor"
    target_label: int = 0
    poison_fraction: float = 0.5
    poison_mode: str = "replace"
    patch_size: int = 16
    patch_value: float = 2.0


@dataclass(frozen=True)
class ImagePoisonView:
    """A lazy view that duplicates or patches selected rows without copying a split."""

    source: object
    source_rows: np.ndarray
    triggered: np.ndarray
    attack: ImagePatchBackdoorAttack

    def __len__(self) -> int:
        return len(self.source_rows)

    def take(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        pixels = np.asarray(self.source.take(self.source_rows[rows]))
        mask = self.triggered[rows]
        if not np.any(mask):
            return pixels
        patched = self.attack.apply_image_trigger(pixels[mask])
        # Preserve learned float32 patches when the source cache is float16.
        pixels = pixels.astype(np.result_type(pixels.dtype, patched.dtype), copy=True)
        pixels[mask] = patched
        return pixels


@ATTACKS.register("image_patch_backdoor")
class ImagePatchBackdoorAttack(BaseAttack):
    HOOKS = frozenset({"poison_images"})
    SEES = frozenset()

    def __init__(self, config: ImagePatchConfig) -> None:
        super().__init__(config)
        if not 0 <= config.poison_fraction <= 1:
            raise ValueError("poison_fraction must be in [0, 1]")
        if config.poison_mode not in ("replace", "append"):
            raise ValueError("poison_mode must be 'replace' or 'append'")
        if config.patch_size < 1 or not np.isfinite(config.patch_value):
            raise ValueError("patch_size must be positive and patch_value finite")
        self.cfg = config

    @property
    def target_label(self) -> int:
        return self.cfg.target_label

    def apply_image_trigger(self, pixels):
        array = np.asarray(pixels)
        if array.ndim not in (3, 4) or array.shape[-3] != 3:
            raise ValueError("image trigger needs (3,H,W) or (B,3,H,W) pixels")
        if self.cfg.patch_size > min(array.shape[-2:]):
            raise ValueError("patch_size exceeds image dimensions")
        result = array.copy()
        result[..., -self.cfg.patch_size:, -self.cfg.patch_size:] = self.cfg.patch_value
        return result

    def poison_images(self, images, labels, client_id, round_idx, rng):
        if not self.is_active(client_id, round_idx):
            return images, labels
        candidates = self._poison_candidates(labels)
        count = int(self.cfg.poison_fraction * len(candidates))
        if count == 0:
            return images, labels
        # The paired clean arm must consume the same minibatch RNG stream.
        selected = copy.deepcopy(rng).choice(candidates, size=count, replace=False)
        n = len(images)
        if self.cfg.poison_mode == "replace":
            source_rows = np.arange(n, dtype=np.int64)
            triggered = np.zeros(n, dtype=bool)
            triggered[selected] = True
            poisoned_labels = list(labels)
            for row in selected:
                poisoned_labels[int(row)] = self.target_label
        else:
            source_rows = np.concatenate((np.arange(n), selected)).astype(np.int64)
            triggered = np.concatenate((np.zeros(n, dtype=bool), np.ones(count, dtype=bool)))
            poisoned_labels = [*labels, *([self.target_label] * count)]
        return ImagePoisonView(images, source_rows, triggered, self), poisoned_labels

    def _poison_candidates(self, labels):
        return [i for i, label in enumerate(labels) if label != self.target_label]
