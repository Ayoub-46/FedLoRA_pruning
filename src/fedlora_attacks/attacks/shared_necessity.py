"""Pruning-aware backdoors trained against clean-feasible channel masks.

The inner mask search uses only the malicious client's original shard and its
own triggered copies. It approximates the Stage 1 diagnostic search; the
outer objective adds target-label loss under the selected hard mask to the
ordinary poisoned-data training loss. No server validation data are read.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..analysis.channel_masks import ADAPTER, ADAPTER_HEAD, HEAD, WHOLE, ChannelMasker, Component
from .base import ATTACKS
from .image_patch_backdoor import ImagePatchBackdoorAttack, ImagePatchConfig
from .x4_backdoor import X4BackdoorAttack, X4Config

DEFAULT_SCOPES = (ADAPTER, ADAPTER_HEAD, "head_only", WHOLE)
DEFAULT_COUNTS = (16, 64, 256, 1024, 2048)
DEFAULT_PENALTIES = (0.0, 1.0, 3.0)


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


@dataclass(frozen=True)
class MaskChoice:
    scope: str
    components: tuple[Component, ...]
    clean_accuracy: float
    asr: float
    target_loss: float


class _SharedNecessity:
    """Common local mask search and batch objective for text and image attacks."""

    cfg: SharedNecessityConfig | ImageSharedNecessityConfig

    def _init_shared_necessity(self) -> None:
        cfg = self.cfg
        if not math.isfinite(cfg.robust_weight) or cfg.robust_weight < 0:
            raise ValueError("robust_weight must be finite and nonnegative")
        if not math.isfinite(cfg.robust_start_asr) or not 0 <= cfg.robust_start_asr <= 1:
            raise ValueError("robust_start_asr must be in [0, 1]")
        if not math.isfinite(cfg.clean_budget_pp) or not 0 <= cfg.clean_budget_pp <= 100:
            raise ValueError("clean_budget_pp must be in [0, 100]")
        if min(cfg.fit_size, cfg.selection_size, cfg.probe_batch_size, cfg.refresh_rounds) < 1:
            raise ValueError("probe sizes and refresh_rounds must be positive")
        if not cfg.mask_counts or any(count < 1 for count in cfg.mask_counts):
            raise ValueError("mask_counts must contain positive counts")
        if not cfg.clean_penalties or any(
            not math.isfinite(value) or value < 0 for value in cfg.clean_penalties
        ):
            raise ValueError("clean_penalties must be finite and nonnegative")
        if not cfg.mask_scopes or any(scope not in DEFAULT_SCOPES for scope in cfg.mask_scopes):
            raise ValueError(f"mask_scopes must be drawn from {DEFAULT_SCOPES}")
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
        if triggered:
            rows = [i for i in rows if int(labels[i]) != self.target_label]
            targets = [self.target_label] * len(rows)
        else:
            targets = [int(labels[i]) for i in rows]
        if not rows:
            raise ValueError("shared-necessity probe has no eligible triggered examples")
        logits = self._logits(model, inputs, rows, device, triggered=triggered).float()
        target = torch.as_tensor(targets, dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, target)

    def _gate_scores(self, model, masks, inputs, labels, rows, device):
        gates = masks.set_soft_ones(device)
        names = list(gates)
        tensors = list(gates.values())
        scores = []
        for triggered in (False, True):
            loss = self._loss(model, inputs, labels, rows, device, triggered=triggered)
            gradients = torch.autograd.grad(loss, tensors, allow_unused=True)
            current = {}
            for name, gradient, gate in zip(names, gradients, tensors, strict=True):
                value = torch.zeros_like(gate) if gradient is None else -gradient.detach()
                value = value.float().cpu()
                if not torch.isfinite(value).all():
                    raise ValueError(f"nonfinite gate gradient at {name}")
                current[name] = value
            scores.append(current)
        masks.set_zeros([])
        return scores[0], scores[1]

    def _rank(self, clean, backdoor, penalty: float, allowed: set[str]):
        names = [name for name in sorted(clean) if name in allowed]
        offsets = [0]
        chunks = []
        for name in names:
            score = backdoor[name] - penalty * clean[name].clamp_min(0)
            chunks.append(score)
            offsets.append(offsets[-1] + len(score))
        if not chunks:
            return []
        values = torch.cat(chunks)
        top = torch.argsort(values, descending=True, stable=True)[:max(self.cfg.mask_counts)]
        result = []
        for flat in top.tolist():
            index = bisect_right(offsets, flat) - 1
            result.append(Component(names[index], flat - offsets[index]))
        return result

    def _evaluate(self, model, inputs, labels, rows, device):
        correct = 0
        clean_count = 0
        target_hits = 0
        target_count = 0
        target_loss = 0.0
        with torch.no_grad():
            for start in range(0, len(rows), self.cfg.probe_batch_size):
                batch = rows[start:start + self.cfg.probe_batch_size]
                clean_logits = self._logits(
                    model, inputs, batch, device, triggered=False
                ).float()
                if not torch.isfinite(clean_logits).all():
                    return None
                clean_target = torch.as_tensor(
                    [int(labels[i]) for i in batch], device=clean_logits.device
                )
                correct += int((clean_logits.argmax(-1) == clean_target).sum())
                clean_count += len(batch)
                eligible = [i for i in batch if int(labels[i]) != self.target_label]
                if not eligible:
                    continue
                poisoned_logits = self._logits(
                    model, inputs, eligible, device, triggered=True
                ).float()
                if not torch.isfinite(poisoned_logits).all():
                    return None
                target = torch.full(
                    (len(eligible),), self.target_label,
                    dtype=torch.long, device=poisoned_logits.device,
                )
                target_hits += int((poisoned_logits.argmax(-1) == target).sum())
                target_count += len(eligible)
                target_loss += float(F.cross_entropy(
                    poisoned_logits, target, reduction="sum"
                ))
        if target_count == 0:
            return None
        return correct / clean_count, target_hits / target_count, target_loss / target_count

    def _search(self, model, inputs, labels, client_id, round_idx, device):
        probe = self._probe_rows(labels, client_id, round_idx)
        if probe is None:
            self._choice = None
            self._search_record = {"status": "insufficient_non_target_examples"}
            return
        fit, selection = probe
        was_training = model.model.training
        model.model.eval()
        try:
            baseline = self._evaluate(model, inputs, labels, selection, device)
            if baseline is None:
                raise ValueError("nonfinite or empty intact attacker selection probe")
            if baseline[1] < self.cfg.robust_start_asr:
                self._choice = MaskChoice("warmup", (), *baseline)
                self._search_record = {
                    "status": "warmup", "probe_fit_size": len(fit),
                    "probe_selection_size": len(selection),
                    "candidate_count": 0, "feasible_count": 0,
                    "intact_clean_accuracy": baseline[0], "intact_asr": baseline[1],
                    "selected_scope": "warmup", "selected_count": 0,
                    "selected_clean_accuracy": baseline[0],
                    "selected_asr": baseline[1],
                }
                return
            best = MaskChoice("intact", (), *baseline)
            candidates = 0
            feasible = 0
            for scope in self.cfg.mask_scopes:
                setting = ADAPTER_HEAD if scope == "head_only" else scope
                with ChannelMasker(model, setting) as masks:
                    clean_scores, backdoor_scores = self._gate_scores(
                        model, masks, inputs, labels, fit, device
                    )
                    allowed = {HEAD} if scope == "head_only" else set(masks.sizes)
                    seen: set[tuple[Component, ...]] = set()
                    for penalty in self.cfg.clean_penalties:
                        ranked = self._rank(
                            clean_scores, backdoor_scores, penalty, allowed
                        )
                        for count in self.cfg.mask_counts:
                            components = tuple(ranked[:count])
                            if not components or components in seen:
                                continue
                            seen.add(components)
                            candidates += 1
                            masks.set_zeros(components)
                            result = self._evaluate(
                                model, inputs, labels, selection, device
                            )
                            if result is None:
                                continue
                            clean_accuracy, asr, target_loss = result
                            if clean_accuracy + 1e-9 < (
                                baseline[0] - self.cfg.clean_budget_pp / 100
                            ):
                                continue
                            feasible += 1
                            choice = MaskChoice(
                                scope, components, clean_accuracy, asr, target_loss
                            )
                            if (choice.asr, -choice.target_loss,
                                    -choice.clean_accuracy, len(choice.components)) < (
                                best.asr, -best.target_loss,
                                -best.clean_accuracy, len(best.components)
                            ):
                                best = choice
                    masks.set_zeros([])
            self._choice = best
            self._search_record = {
                "status": "selected", "probe_fit_size": len(fit),
                "probe_selection_size": len(selection),
                "candidate_count": candidates, "feasible_count": feasible,
                "intact_clean_accuracy": baseline[0], "intact_asr": baseline[1],
                "selected_scope": best.scope,
                "selected_count": len(best.components),
                "selected_clean_accuracy": best.clean_accuracy,
                "selected_asr": best.asr,
            }
        finally:
            model.model.train(was_training)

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
