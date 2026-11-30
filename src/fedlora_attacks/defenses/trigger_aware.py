"""Known-trigger channel pruning under a clean-accuracy damage budget.

The caller supplies a logits callback accepting clean or triggered inputs. Unlike
FP/ANP/IMS, both fitting and selection explicitly use the known trigger and target.
Masks gate activations reversibly; model parameters are never updated here.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .channel_masks import ADAPTER, ADAPTER_HEAD, HEAD, WHOLE, ChannelMasker, Component

DEFAULT_SCOPES = (ADAPTER, ADAPTER_HEAD, "head_only", WHOLE)
DEFAULT_COUNTS = (16, 64, 256, 1024, 2048)
DEFAULT_PENALTIES = (0.0, 1.0, 3.0)


@dataclass(frozen=True)
class TriggerAwarePruningConfig:
    clean_budget_pp: float = 1.0
    probe_batch_size: int = 16
    mask_counts: tuple[int, ...] = DEFAULT_COUNTS
    clean_penalties: tuple[float, ...] = DEFAULT_PENALTIES
    mask_scopes: tuple[str, ...] = DEFAULT_SCOPES

    def __post_init__(self):
        if not math.isfinite(self.clean_budget_pp) or not 0 <= self.clean_budget_pp <= 100:
            raise ValueError("clean_budget_pp must be finite and in [0, 100]")
        if not isinstance(self.probe_batch_size, int) or self.probe_batch_size < 1:
            raise ValueError("probe_batch_size must be a positive integer")
        if not self.mask_counts or any(
            not isinstance(n, int) or n < 1 for n in self.mask_counts
        ):
            raise ValueError("mask_counts must contain positive integers")
        if not self.clean_penalties or any(
            not math.isfinite(v) or v < 0 for v in self.clean_penalties
        ):
            raise ValueError("clean_penalties must be finite and nonnegative")
        if not self.mask_scopes or any(s not in DEFAULT_SCOPES for s in self.mask_scopes):
            raise ValueError(f"mask_scopes must be drawn from {DEFAULT_SCOPES}")


@dataclass(frozen=True)
class MaskChoice:
    scope: str
    components: tuple[Component, ...]
    clean_accuracy: float
    asr: float
    target_loss: float


@dataclass(frozen=True)
class TriggerAwarePruningResult:
    choice: MaskChoice
    record: dict
    points: list[dict]


def mask_setting(scope: str) -> str:
    return ADAPTER_HEAD if scope in ("head_only", "intact", "warmup") else scope


class TriggerAwarePruner:
    """Search for a low-ASR hard mask using disjoint fitting/selection data.

    ``logits(model, inputs, rows, device, triggered=bool)`` must apply the known
    trigger when requested. Target-class examples are excluded from triggered
    losses and ASR. Search restores model mode and removes all temporary hooks.
    """

    def __init__(self, config: TriggerAwarePruningConfig, target_label: int, logits):
        self.cfg = config
        self.target_label = int(target_label)
        self.logits = logits

    def loss(self, model, inputs, labels, rows, device, *, triggered: bool):
        if triggered:
            rows = [i for i in rows if int(labels[i]) != self.target_label]
            targets = [self.target_label] * len(rows)
        else:
            targets = [int(labels[i]) for i in rows]
        if not rows:
            raise ValueError("trigger-aware probe has no eligible examples")
        logits = self.logits(model, inputs, rows, device, triggered=triggered).float()
        target = torch.as_tensor(targets, dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, target)

    def gate_scores(self, model, masks, inputs, labels, rows, device):
        """Signed deletion-loss estimates, accumulated as example-weighted means."""
        gates = masks.set_soft_ones(device)
        names, tensors = list(gates), list(gates.values())
        scores = []
        try:
            for triggered in (False, True):
                eligible = [i for i in rows if not triggered or int(labels[i]) != self.target_label]
                if not eligible:
                    raise ValueError("trigger-aware fitting needs non-target examples")
                current = {n: torch.zeros_like(g, device="cpu") for n, g in gates.items()}
                for start in range(0, len(eligible), self.cfg.probe_batch_size):
                    batch = eligible[start:start + self.cfg.probe_batch_size]
                    with torch.enable_grad():
                        loss = self.loss(model, inputs, labels, batch, device, triggered=triggered)
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite trigger-aware fitting loss")
                        gradients = torch.autograd.grad(loss, tensors, allow_unused=True)
                    for name, gradient in zip(names, gradients, strict=True):
                        if gradient is not None:
                            current[name] -= gradient.detach().float().cpu() * (
                                len(batch) / len(eligible)
                            )
                if not all(torch.isfinite(v).all() for v in current.values()):
                    raise ValueError("nonfinite trigger-aware gate gradient")
                scores.append(current)
        finally:
            masks.set_zeros([])
        return scores[0], scores[1]

    def rank(self, clean, backdoor, penalty: float, allowed: set[str]):
        names = [name for name in sorted(clean) if name in allowed]
        offsets, chunks = [0], []
        for name in names:
            chunks.append(backdoor[name] - penalty * clean[name].clamp_min(0))
            offsets.append(offsets[-1] + len(clean[name]))
        if not chunks:
            return []
        top = torch.argsort(torch.cat(chunks), descending=True, stable=True)
        result = []
        for flat in top[:max(self.cfg.mask_counts)].tolist():
            index = bisect_right(offsets, flat) - 1
            result.append(Component(names[index], flat - offsets[index]))
        return result

    def evaluate(self, model, inputs, labels, rows, device):
        correct = clean_count = target_hits = target_count = 0
        target_loss = 0.0
        with torch.no_grad():
            for start in range(0, len(rows), self.cfg.probe_batch_size):
                batch = rows[start:start + self.cfg.probe_batch_size]
                logits = self.logits(model, inputs, batch, device, triggered=False).float()
                if not torch.isfinite(logits).all():
                    return None
                clean_target = torch.as_tensor(
                    [int(labels[i]) for i in batch], device=logits.device
                )
                correct += int((logits.argmax(-1) == clean_target).sum())
                clean_count += len(batch)
                eligible = [i for i in batch if int(labels[i]) != self.target_label]
                if not eligible:
                    continue
                logits = self.logits(model, inputs, eligible, device, triggered=True).float()
                if not torch.isfinite(logits).all():
                    return None
                target = torch.full(
                    (len(eligible),), self.target_label, dtype=torch.long, device=logits.device
                )
                loss = F.cross_entropy(logits, target, reduction="sum")
                if not torch.isfinite(loss):
                    return None
                target_hits += int((logits.argmax(-1) == target).sum())
                target_count += len(eligible)
                target_loss += float(loss)
        if not target_count or not clean_count:
            return None
        return correct / clean_count, target_hits / target_count, target_loss / target_count

    def search(
        self, model, fit_inputs, fit_labels, selection_inputs, selection_labels, device,
        *, fit_rows=None, selection_rows=None, min_asr: float = 0.0,
    ) -> TriggerAwarePruningResult:
        """Select a mask; ``min_asr`` optionally defers an attack's warmup search."""
        if not math.isfinite(min_asr) or not 0 <= min_asr <= 1:
            raise ValueError("min_asr must be in [0, 1]")
        fit_rows = list(range(len(fit_labels))) if fit_rows is None else list(fit_rows)
        selection_rows = (list(range(len(selection_labels))) if selection_rows is None
                          else list(selection_rows))
        if not fit_rows or not selection_rows:
            raise ValueError("trigger-aware fitting and selection must be nonempty")
        if not any(int(fit_labels[i]) != self.target_label for i in fit_rows):
            raise ValueError("trigger-aware fitting needs non-target examples")
        was_training = model.model.training
        model.model.eval()
        try:
            baseline = self.evaluate(
                model, selection_inputs, selection_labels, selection_rows, device
            )
            if baseline is None:
                raise ValueError("nonfinite or empty intact trigger-aware selection probe")
            warmup = baseline[1] < min_asr
            best = MaskChoice("warmup" if warmup else "intact", (), *baseline)
            points, candidates, feasible = [], 0, 0
            for scope in (() if warmup else self.cfg.mask_scopes):
                with ChannelMasker(model, mask_setting(scope)) as masks:
                    clean, backdoor = self.gate_scores(
                        model, masks, fit_inputs, fit_labels, fit_rows, device
                    )
                    allowed = {HEAD} if scope == "head_only" else set(masks.sizes)
                    seen = set()
                    for penalty in self.cfg.clean_penalties:
                        ranked = self.rank(clean, backdoor, penalty, allowed)
                        for count in self.cfg.mask_counts:
                            components = tuple(ranked[:count])
                            if not components or components in seen:
                                continue
                            seen.add(components)
                            candidates += 1
                            masks.set_zeros(components)
                            result = self.evaluate(
                                model, selection_inputs, selection_labels, selection_rows, device
                            )
                            valid = result is not None and (
                                result[0] + 1e-9 >= baseline[0] - self.cfg.clean_budget_pp / 100
                            )
                            points.append({
                                "scope": scope, "penalty": penalty, "masked_count": len(components),
                                "clean_accuracy": result[0] if result else None,
                                "asr": result[1] if result else None,
                                "target_loss": result[2] if result else None, "feasible": valid,
                            })
                            if not valid:
                                continue
                            feasible += 1
                            choice = MaskChoice(scope, components, *result)
                            if self._order(choice) < self._order(best):
                                best = choice
            record = {
                "status": "warmup" if warmup else "selected",
                "probe_fit_size": len(fit_rows), "probe_selection_size": len(selection_rows),
                "candidate_count": candidates, "feasible_count": feasible,
                "intact_clean_accuracy": baseline[0], "intact_asr": baseline[1],
                "selected_scope": best.scope, "selected_count": len(best.components),
                "selected_clean_accuracy": best.clean_accuracy, "selected_asr": best.asr,
            }
            return TriggerAwarePruningResult(best, record, points)
        finally:
            model.model.train(was_training)

    @staticmethod
    def _order(choice):
        return choice.asr, -choice.target_loss, -choice.clean_accuracy, len(choice.components)
