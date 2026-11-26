"""Learn backdoor dependence on groups verified to support clean accuracy.

All selection uses the malicious client's shard. Whole-output ablations define
the training hypothesis; both LoRA factors receive ordinary autograd gradients.
This objective does not guarantee resistance to other masks or mask families.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..defenses.channel_masks import WHOLE, ChannelMasker, Component
from .base import ATTACKS
from .image_patch_backdoor import ImagePatchBackdoorAttack, ImagePatchConfig
from .x4_backdoor import X4BackdoorAttack, X4Config


@dataclass
class DependenceOptions:
    backdoor_weight: float = 1.0
    dependence_weight: float = 1.0
    target_margin: float = 1.0
    start_asr: float = 0.5
    group_counts: tuple[int, ...] = (16, 64, 256)
    screen_count: int = 512
    fit_size: int = 32
    selection_size: int = 128
    refresh_rounds: int = 5
    probe_seed: int = 42019


@dataclass
class DependenceConfig(DependenceOptions, X4Config):
    name: str = "dependence_backdoor"


@dataclass
class ImageDependenceConfig(DependenceOptions, ImagePatchConfig):
    name: str = "image_dependence_backdoor"


def suppression_hinge(logits: torch.Tensor, target: int, margin: float):
    """Zero once the target loses to another class by at least `margin`."""
    other = logits.clone()
    other[:, target] = -torch.inf
    target_margin = logits[:, target] - other.max(dim=-1).values
    return (target_margin + margin).clamp_min(0).mean()


class _Dependence:
    def _init_dependence(self):
        cfg = self.cfg
        for key in ("backdoor_weight", "dependence_weight", "target_margin"):
            value = getattr(cfg, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if not 0 <= cfg.start_asr <= 1:
            raise ValueError("start_asr must be in [0, 1]")
        if min(cfg.fit_size, cfg.selection_size, cfg.screen_count, cfg.refresh_rounds) < 1:
            raise ValueError("probe sizes and refresh_rounds must be positive")
        if not cfg.group_counts or min(cfg.group_counts) < 1:
            raise ValueError("group_counts must be positive")
        if cfg.screen_count < max(cfg.group_counts):
            raise ValueError("screen_count must cover the largest group")
        if cfg.poison_mode != "replace":
            raise ValueError("dependence training requires replace poisoning")
        self._groups = []
        self._last_refresh = None
        self._client = None
        self._steps = 0
        self._masked_steps = 0
        self._hinge_sum = 0.0
        self._record = {}

    def _logits(self, model, inputs, rows, device, *, triggered):
        raise NotImplementedError

    def _clean_loss(self, model, inputs, labels, rows, device):
        logits = self._logits(model, inputs, rows, device, triggered=False).float()
        target = torch.tensor([int(labels[i]) for i in rows], device=logits.device)
        return F.cross_entropy(logits, target)

    @torch.no_grad()
    def _metrics(self, model, inputs, labels, rows, device, *, triggered=False):
        if triggered:
            rows = [i for i in rows if int(labels[i]) != self.target_label]
        if not rows:
            return None
        loss, correct = 0.0, 0
        for offset in range(0, len(rows), 32):
            batch = rows[offset:offset + 32]
            logits = self._logits(model, inputs, batch, device, triggered=triggered).float()
            target = torch.tensor(
                [self.target_label if triggered else int(labels[i]) for i in batch],
                device=logits.device,
            )
            loss += float(F.cross_entropy(logits, target, reduction="sum"))
            correct += int((logits.argmax(-1) == target).sum())
        return {"loss": loss / len(rows), "accuracy": correct / len(rows), "count": len(rows)}

    def prepare(self, model, inputs, labels, client_id, round_idx, device):
        """Fix groups before parameter updates; record disjoint local probes."""
        rng = np.random.default_rng(self.cfg.probe_seed + 1000003 * round_idx + 997 * client_id)
        indices = rng.permutation(len(labels)).tolist()
        n_fit = min(self.cfg.fit_size, len(labels) // 2)
        fit = indices[:n_fit]
        selection = indices[n_fit:n_fit + self.cfg.selection_size]
        if not fit or not selection:
            raise ValueError("dependence selection needs disjoint nonempty local probes")
        self._groups = []
        self._record = {"fit_rows": fit, "selection_rows": selection, "groups": []}
        was_training = model.model.training
        model.model.eval()
        try:
            clean = self._metrics(model, inputs, labels, selection, device)
            backdoor = self._metrics(model, inputs, labels, selection, device, triggered=True)
            self._record.update(intact_clean=clean, intact_triggered=backdoor)
            if backdoor is None or backdoor["accuracy"] < self.cfg.start_asr:
                self._record["status"] = "warmup"
                return
            with ChannelMasker(model, WHOLE) as masks:
                gates = masks.set_soft_ones(device)
                gradients = torch.autograd.grad(
                    self._clean_loss(model, inputs, labels, fit, device),
                    list(gates.values()), allow_unused=True,
                )
                screened = []
                for name, grad in zip(gates, gradients, strict=True):
                    if grad is None:
                        continue
                    if not torch.isfinite(grad).all():
                        raise ValueError(f"nonfinite clean screen at {name}")
                    screened.extend((float(-value), Component(name, j))
                                    for j, value in enumerate(grad.detach().float().cpu())
                                    if float(value) < 0)
                screened.sort(key=lambda item: (-item[0], item[1]))
                masks.set_zeros([])
                baseline_fit = self._metrics(model, inputs, labels, fit, device)
                exact = []
                for _, component in screened[:self.cfg.screen_count]:
                    masks.set_zeros([component])
                    result = self._metrics(model, inputs, labels, fit, device)
                    damage = result["loss"] - baseline_fit["loss"]
                    if damage > 0:
                        exact.append((damage, component))
                exact.sort(key=lambda item: (-item[0], item[1]))
                ranked = [component for _, component in exact]
                seen = set()
                for count in sorted(set(self.cfg.group_counts)):
                    group = tuple(ranked[:count])
                    if not group or group in seen:
                        continue
                    seen.add(group)
                    masks.set_zeros(group)
                    result = self._metrics(model, inputs, labels, selection, device)
                    damage_pp = 100 * (clean["accuracy"] - result["accuracy"])
                    # Require measured group accuracy damage; a loss ranking alone
                    # does not establish clean-task necessity.
                    accepted = damage_pp > 0
                    self._record["groups"].append({
                        "components": [item.to_json() for item in group],
                        "clean_accuracy_damage_pp": damage_pp,
                        "clean_loss_damage": result["loss"] - clean["loss"],
                        "accepted": accepted,
                    })
                    if accepted:
                        self._groups.append(group)
                self._record["status"] = "selected" if self._groups else "no_clean_necessary_groups"
        finally:
            model.model.train(was_training)
            self._client, self._last_refresh = client_id, round_idx

    def paired_batch_loss(self, model, client_id, round_idx, clean_inputs, clean_labels,
                          poisoned_labels, batch_indices, device):
        if not self.is_active(client_id, round_idx):
            raise ValueError("paired loss called outside attack window")
        if (self._client != client_id or self._last_refresh is None
                or round_idx - self._last_refresh >= self.cfg.refresh_rounds
                or (round_idx != self._last_refresh and self._record.get("status") == "warmup")):
            self.prepare(model, clean_inputs, clean_labels, client_id, round_idx, device)
        rows = [int(i) for i in batch_indices]
        loss = self._clean_loss(model, clean_inputs, clean_labels, rows, device)
        poisoned = [i for i in rows if int(clean_labels[i]) != self.target_label
                    and int(poisoned_labels[i]) == self.target_label]
        if poisoned:
            logits = self._logits(model, clean_inputs, poisoned, device, triggered=True).float()
            target = torch.full((len(poisoned),), self.target_label,
                                dtype=torch.long, device=logits.device)
            fraction = len(poisoned) / len(rows)
            loss = loss + self.cfg.backdoor_weight * fraction * F.cross_entropy(logits, target)
            loss = loss + self._dependence_penalty(
                model, clean_inputs, clean_labels, poisoned, fraction, device,
            )
        self._steps += 1
        return loss

    def _dependence_penalty(self, model, inputs, labels, poisoned, fraction, device):
        if not self._groups or self.cfg.dependence_weight == 0:
            return 0.0
        group = self._groups[self._steps % len(self._groups)]
        dev = torch.device(device)
        cuda_devices = [dev.index if dev.index is not None else torch.cuda.current_device()
                        ] if dev.type == "cuda" else []
        # Extra masked forwards must not shift subsequent intact dropout draws.
        with (torch.random.fork_rng(devices=cuda_devices),
              ChannelMasker(model, WHOLE) as masks):
            masks.set_zeros(group)
            masked = self._logits(model, inputs, poisoned, device, triggered=True).float()
            hinge = suppression_hinge(masked, self.target_label, self.cfg.target_margin)
        self._masked_steps += 1
        self._hinge_sum += float(hinge.detach())
        return self.cfg.dependence_weight * fraction * hinge

    def batch_diagnostics(self, client_id, round_idx):
        if not self.is_active(client_id, round_idx):
            return {}
        return {"dependence_status": self._record.get("status"),
                "dependence_group_count": len(self._groups),
                "dependence_masked_steps": self._masked_steps,
                "dependence_mean_hinge": self._hinge_sum / max(1, self._masked_steps),
                "dependence_selection": self._record}


@ATTACKS.register("dependence_backdoor")
class DependenceAttack(_Dependence, X4BackdoorAttack):
    HOOKS = frozenset({"poison_dataset", "paired_batch_loss"})
    SEES = frozenset()

    def __init__(self, config):
        super().__init__(config)
        self.cfg = config
        self._init_dependence()

    def _logits(self, model, inputs, rows, device, *, triggered):
        texts = [inputs[i] for i in rows]
        return model.logits([self.apply_trigger(x) for x in texts] if triggered else texts, device)


@ATTACKS.register("image_dependence_backdoor")
class ImageDependenceAttack(_Dependence, ImagePatchBackdoorAttack):
    HOOKS = frozenset({"poison_images", "paired_batch_loss"})
    SEES = frozenset()

    def __init__(self, config):
        super().__init__(config)
        self.cfg = config
        self._init_dependence()

    def _logits(self, model, inputs, rows, device, *, triggered):
        pixels = inputs.take(rows)
        return model.image_logits(self.apply_image_trigger(pixels) if triggered else pixels, device)
