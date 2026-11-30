"""Pruning-aware backdoors trained against clean-feasible channel masks.

The shared trigger-aware defense searches only the malicious client's original
shard and its own triggered copies. It approximates the Stage 1 diagnostic search; the
outer objective adds target-label loss under the selected hard mask to the
ordinary poisoned-data training loss. No server validation data are read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..defenses.channel_masks import ADAPTER_HEAD, ChannelMasker
from ..defenses.trigger_aware import (
    DEFAULT_COUNTS,
    DEFAULT_PENALTIES,
    DEFAULT_SCOPES,
    MaskChoice,
    TriggerAwarePruner,
    TriggerAwarePruningConfig,
)
from .base import ATTACKS
from .image_patch_backdoor import ImagePatchBackdoorAttack, ImagePatchConfig
from .x4_backdoor import X4BackdoorAttack, X4Config


@dataclass
class SharedNecessityConfig(X4Config):
    name: str = "shared_necessity_backdoor"
    robust_weight: float = 1.0
    robust_start_asr: float = 0.5
    clean_budget_pp: float = 1.0
    fit_size: int = 16
    selection_size: int = 128
    probe_batch_size: int = 16
    refresh_rounds: int = 5
    mask_counts: tuple[int, ...] = DEFAULT_COUNTS
    clean_penalties: tuple[float, ...] = DEFAULT_PENALTIES
    mask_scopes: tuple[str, ...] = DEFAULT_SCOPES
    probe_seed: int = 42019


@dataclass
class ImageSharedNecessityConfig(ImagePatchConfig):
    name: str = "image_shared_necessity_backdoor"
    robust_weight: float = 1.0
    robust_start_asr: float = 0.5
    clean_budget_pp: float = 1.0
    fit_size: int = 16
    selection_size: int = 128
    probe_batch_size: int = 16
    refresh_rounds: int = 5
    mask_counts: tuple[int, ...] = DEFAULT_COUNTS
    clean_penalties: tuple[float, ...] = DEFAULT_PENALTIES
    mask_scopes: tuple[str, ...] = DEFAULT_SCOPES
    probe_seed: int = 42019


class _SharedNecessity:
    """Common local mask search and batch objective for text and image attacks."""

    cfg: SharedNecessityConfig | ImageSharedNecessityConfig

    def _init_shared_necessity(self) -> None:
        cfg = self.cfg
        if not math.isfinite(cfg.robust_weight) or cfg.robust_weight < 0:
            raise ValueError("robust_weight must be finite and nonnegative")
        if not math.isfinite(cfg.robust_start_asr) or not 0 <= cfg.robust_start_asr <= 1:
            raise ValueError("robust_start_asr must be in [0, 1]")
        if min(cfg.fit_size, cfg.selection_size, cfg.probe_batch_size, cfg.refresh_rounds) < 1:
            raise ValueError("probe sizes and refresh_rounds must be positive")
        self._pruner = TriggerAwarePruner(
            TriggerAwarePruningConfig(
                clean_budget_pp=cfg.clean_budget_pp, probe_batch_size=cfg.probe_batch_size,
                mask_counts=tuple(cfg.mask_counts), clean_penalties=tuple(cfg.clean_penalties),
                mask_scopes=tuple(cfg.mask_scopes),
            ), self.target_label, self._logits,
        )
        if cfg.poison_mode != "replace":
            raise ValueError("shared-necessity pairing requires poison_mode='replace'")
        self._choice: MaskChoice | None = None
        self._choice_client: int | None = None
        self._choice_round: int | None = None
        self._last_search_round: int | None = None
        self._search_record: dict = {}
        self._masked_loss_steps = 0

    def _logits(self, model, inputs, rows: list[int], device, *, triggered: bool):
        raise NotImplementedError

    def _probe_rows(self, labels, client_id: int, round_idx: int):
        non_target = [i for i, label in enumerate(labels) if int(label) != self.target_label]
        if len(non_target) < 2:
            return None
        rng = np.random.default_rng(
            self.cfg.probe_seed + 1000003 * round_idx + 997 * client_id
        )
        anchors = rng.choice(non_target, size=2, replace=False).tolist()
        remaining = [int(i) for i in rng.permutation(len(labels)) if int(i) not in anchors]
        fit_count = min(self.cfg.fit_size, max(1, len(labels) // 3))
        selection_count = min(self.cfg.selection_size, len(labels) - fit_count)
        fit = [anchors[0], *remaining[:fit_count - 1]]
        selection = [
            anchors[1], *remaining[fit_count - 1:fit_count + selection_count - 2]
        ]
        return fit, selection

    def _loss(self, model, inputs, labels, rows, device, *, triggered: bool):
        return self._pruner.loss(model, inputs, labels, rows, device, triggered=triggered)

    def _search(self, model, inputs, labels, client_id, round_idx, device):
        probe = self._probe_rows(labels, client_id, round_idx)
        if probe is None:
            self._choice = None
            self._search_record = {"status": "insufficient_non_target_examples"}
            return
        fit, selection = probe
        result = self._pruner.search(
            model, inputs, labels, inputs, labels, device,
            fit_rows=fit, selection_rows=selection, min_asr=self.cfg.robust_start_asr,
        )
        self._choice = result.choice
        self._search_record = result.record

    def batch_penalty(
        self, model, client_id, round_idx, clean_inputs, clean_labels,
        batch_indices, device,
    ):
        if not self.is_active(client_id, round_idx) or self.cfg.robust_weight == 0:
            return 0.0
        if not clean_labels:
            return 0.0
        refresh = (
            self._choice_client != client_id
            or self._choice_round is None
            or (round_idx != self._choice_round and self._choice is not None
                and self._choice.scope == "warmup")
            or (round_idx != self._choice_round and
                (round_idx - self.cfg.attack_start_round) % self.cfg.refresh_rounds == 0)
        )
        if refresh:
            self._search(model, clean_inputs, clean_labels, client_id, round_idx, device)
            self._last_search_round = round_idx
            self._masked_loss_steps = 0
        self._choice_client = client_id
        self._choice_round = round_idx
        choice = self._choice
        if choice is None or not choice.components:
            return 0.0
        rows = [int(i) % len(clean_labels) for i in batch_indices]
        rows = [i for i in rows if int(clean_labels[i]) != self.target_label]
        if not rows:
            return 0.0
        setting = ADAPTER_HEAD if choice.scope == "head_only" else choice.scope
        with ChannelMasker(model, setting) as masks:
            masks.set_zeros(choice.components)
            loss = self._loss(
                model, clean_inputs, clean_labels, rows, device, triggered=True
            )
        self._masked_loss_steps += 1
        return self.cfg.robust_weight * loss

    def batch_diagnostics(self, client_id, round_idx):
        if not self.is_active(client_id, round_idx):
            return {}
        return {
            **{f"shared_necessity_{key}": value
               for key, value in self._search_record.items()},
            "shared_necessity_masked_loss_steps": self._masked_loss_steps,
            "shared_necessity_last_search_round": self._last_search_round,
        }


@ATTACKS.register("shared_necessity_backdoor")
class SharedNecessityAttack(_SharedNecessity, X4BackdoorAttack):
    HOOKS = frozenset({"poison_dataset", "batch_penalty"})
    SEES = frozenset()

    def __init__(self, config: SharedNecessityConfig) -> None:
        super().__init__(config)
        self.cfg = config
        self._init_shared_necessity()

    def _logits(self, model, inputs, rows, device, *, triggered):
        texts = [inputs[i] for i in rows]
        if triggered:
            texts = [self.apply_trigger(text) for text in texts]
        return model.logits(texts, device)


@ATTACKS.register("image_shared_necessity_backdoor")
class ImageSharedNecessityAttack(_SharedNecessity, ImagePatchBackdoorAttack):
    HOOKS = frozenset({"poison_images", "batch_penalty"})
    SEES = frozenset()

    def __init__(self, config: ImageSharedNecessityConfig) -> None:
        super().__init__(config)
        self.cfg = config
        self._init_shared_necessity()

    def _logits(self, model, inputs, rows, device, *, triggered):
        pixels = inputs.take(rows)
        if triggered:
            pixels = self.apply_image_trigger(pixels)
        return model.image_logits(pixels, device)
