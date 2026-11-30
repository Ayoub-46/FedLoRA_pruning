"""Steer a backdoor gradient into channels needed by the local clean task.

The attacker sees only its original client shard and broadcast model. A clean
whole-projection gate gradient screens output channels. Hard one-channel
deletions rank the screened candidates by actual clean-loss damage. The
backdoor gradient is then projected onto their LoRA B output rows and a
trainable affine or CLIP classifier's selected input columns. LoRA A receives only
the clean gradient because it is shared across output channels. A separate
hard group ablation records whether the screened set really hurts clean loss.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from peft.tuners.lora import LoraLayer

from ..defenses.channel_masks import HEAD, WHOLE, ChannelMasker, Component
from .base import ATTACKS
from .image_patch_backdoor import ImagePatchBackdoorAttack, ImagePatchConfig
from .x4_backdoor import X4BackdoorAttack, X4Config


@dataclass
class SaliencyNecessityConfig(X4Config):
    name: str = "saliency_necessity_backdoor"
    backdoor_weight: float = 1.0
    salient_count: int = 256
    screen_count: int = 512
    fit_size: int = 32
    selection_size: int = 128
    refresh_rounds: int = 5
    probe_seed: int = 42019


@dataclass
class ImageSaliencyNecessityConfig(ImagePatchConfig):
    name: str = "image_saliency_necessity_backdoor"
    backdoor_weight: float = 1.0
    salient_count: int = 256
    screen_count: int = 512
    fit_size: int = 32
    selection_size: int = 128
    refresh_rounds: int = 5
    probe_seed: int = 42019


class _SaliencyNecessity:
    cfg: SaliencyNecessityConfig | ImageSaliencyNecessityConfig

    def _init_saliency(self) -> None:
        cfg = self.cfg
        if not math.isfinite(cfg.backdoor_weight) or cfg.backdoor_weight < 0:
            raise ValueError("backdoor_weight must be finite and nonnegative")
        if min(cfg.salient_count, cfg.screen_count, cfg.fit_size,
               cfg.selection_size, cfg.refresh_rounds) < 1:
            raise ValueError("saliency sizes and refresh_rounds must be positive")
        if cfg.screen_count < cfg.salient_count:
            raise ValueError("screen_count must be at least salient_count")
        if cfg.poison_mode != "replace":
            raise ValueError("saliency pairing requires poison_mode='replace'")
        self._projection: dict[int, torch.Tensor] = {}
        self._selected: tuple[Component, ...] = ()
        self._client: int | None = None
        self._last_refresh: int | None = None
        self._backdoor_steps = 0
        self._record: dict = {}
        self._gradient_summary: dict = {}

    def _logits(self, model, inputs, rows: list[int], device, *, triggered: bool):
        raise NotImplementedError

    def _clean_loss(self, model, inputs, labels, rows, device):
        logits = self._logits(model, inputs, rows, device, triggered=False).float()
        targets = torch.as_tensor(
            [int(labels[i]) for i in rows], dtype=torch.long, device=logits.device,
        )
        return F.cross_entropy(logits, targets)

    def _clean_metrics(self, model, inputs, labels, rows, device):
        losses = 0.0
        correct = 0
        with torch.no_grad():
            for start in range(0, len(rows), 32):
                batch = rows[start:start + 32]
                logits = self._logits(model, inputs, batch, device, triggered=False).float()
                target = torch.as_tensor(
                    [int(labels[i]) for i in batch], dtype=torch.long, device=logits.device,
                )
                losses += float(F.cross_entropy(logits, target, reduction="sum"))
                correct += int((logits.argmax(-1) == target).sum())
        return losses / len(rows), correct / len(rows)

    def _refresh(self, model, inputs, labels, client_id, round_idx, device):
        if not labels:
            raise ValueError("saliency search requires a nonempty client shard")
        rng = np.random.default_rng(
            self.cfg.probe_seed + 1000003 * round_idx + 997 * client_id
        )
        permutation = rng.permutation(len(labels)).tolist()
        fit = permutation[:min(self.cfg.fit_size, len(labels))]
        remaining = permutation[len(fit):]
        selection = remaining[:self.cfg.selection_size] or fit
        was_training = model.model.training
        model.model.eval()
        try:
            with ChannelMasker(model, WHOLE) as masks:
                # A channel is eligible only if its output has a trainable row
                # (or its classifier input has a trainable weight column).
                parameters: dict[str, list[torch.nn.Parameter]] = {}
                for name, module in masks.modules.items():
                    if not isinstance(module, LoraLayer):
                        continue
                    rows = [layer.weight for layer in module.lora_B.values()
                            if layer.weight.requires_grad]
                    if rows:
                        parameters[name] = rows
                if (masks.head_module is not None
                        and masks.head_module.weight.requires_grad):
                    parameters[HEAD] = [masks.head_module.weight]
                elif (masks.clip_classifier is not None
                      and isinstance(masks.clip_classifier.head, torch.nn.Parameter)
                      and masks.clip_classifier.head.requires_grad):
                    # CLIP scores features @ head.T. Its trainable head is a raw
                    # (classes, features) Parameter, not an nn.Linear module.
                    parameters[HEAD] = [masks.clip_classifier.head]
                if not parameters:
                    raise ValueError("no trainable output channel coordinates")

                gates = masks.set_soft_ones(device)
                loss = self._clean_loss(model, inputs, labels, fit, device)
                names = list(gates)
                gradients = torch.autograd.grad(
                    loss, list(gates.values()), allow_unused=True,
                )
                ranked = []
                for name, gradient in zip(names, gradients, strict=True):
                    if name not in parameters or gradient is None:
                        continue
                    damage = -gradient.detach().float().cpu()
                    if not torch.isfinite(damage).all():
                        raise ValueError(f"nonfinite clean importance at {name}")
                    ranked.extend(
                        (float(value), name, channel)
                        for channel, value in enumerate(damage)
                        if float(value) > 0
                    )
                ranked.sort(key=lambda item: (-item[0], item[1], item[2]))
                screened = ranked[:self.cfg.screen_count]
                masks.set_zeros([])
                fit_baseline_loss, _ = self._clean_metrics(
                    model, inputs, labels, fit, device
                )
                exact = []
                for screen_score, name, channel in screened:
                    component = Component(name, channel)
                    masks.set_zeros([component])
                    ablated_fit_loss, _ = self._clean_metrics(
                        model, inputs, labels, fit, device
                    )
                    damage = ablated_fit_loss - fit_baseline_loss
                    if damage > 0:
                        exact.append((damage, screen_score, name, channel))
                exact.sort(key=lambda item: (-item[0], -item[1], item[2], item[3]))
                chosen = exact[:self.cfg.salient_count]
                selected = tuple(Component(name, channel) for _, _, name, channel in chosen)
                masks.set_zeros([])
                baseline_loss, baseline_accuracy = self._clean_metrics(
                    model, inputs, labels, selection, device
                )
                if selected:
                    masks.set_zeros(selected)
                    ablated_loss, ablated_accuracy = self._clean_metrics(
                        model, inputs, labels, selection, device
                    )
                else:
                    ablated_loss, ablated_accuracy = baseline_loss, baseline_accuracy

                selected_by_name: dict[str, list[int]] = {}
                for component in selected:
                    selected_by_name.setdefault(component.module, []).append(component.channel)
                projection: dict[int, torch.Tensor] = {}
                for name, channels in selected_by_name.items():
                    for parameter in parameters[name]:
                        gate = torch.zeros_like(parameter, dtype=torch.bool)
                        if name == HEAD:
                            gate[:, channels] = True
                        else:
                            gate[channels, :] = True
                        projection[id(parameter)] = gate
                self._projection = projection
                self._selected = selected
                self._record = {
                    "projection_version": 2,
                    "status": "selected" if selected else "no_positive_clean_scores",
                    "fit_count": len(fit), "selection_count": len(selection),
                    "eligible_count": sum(masks.sizes[name] for name in parameters),
                    "screened_count": len(screened),
                    "positive_hard_ablation_count": len(exact),
                    "selected_count": len(selected),
                    "selected_module_count": len(selected_by_name),
                    "selected_head_channel_count": len(selected_by_name.get(HEAD, [])),
                    "projected_parameter_count": sum(int(g.sum()) for g in projection.values()),
                    "trainable_parameter_count": sum(
                        p.numel() for p in model.model.parameters() if p.requires_grad),
                    "selected_individual_clean_loss_damage_sum": sum(
                        x[0] for x in chosen
                    ),
                    "hard_clean_loss_damage": ablated_loss - baseline_loss,
                    "hard_clean_accuracy_damage_pp": 100 * (
                        baseline_accuracy - ablated_accuracy
                    ),
                }
        finally:
            model.model.train(was_training)
        self._client = client_id
        self._last_refresh = round_idx
        self._backdoor_steps = 0
        self._gradient_summary = {}

    def record_projected_gradients(self, parameters, clean_gradients, backdoor_gradients, weight):
        """Measure the first eligible batch after selection without altering its gradients."""
        if self._gradient_summary or not any(g is not None for g in backdoor_gradients):
            return
        self._gradient_summary = projection_gradient_summary(
            parameters, clean_gradients, backdoor_gradients, self._projection, weight)

    def projected_batch(
        self, model, client_id, round_idx, clean_inputs, clean_labels,
        poisoned_labels, batch_indices, device,
    ):
        if not self.is_active(client_id, round_idx):
            raise ValueError("projected batch called for an inactive client")
        if self._client != client_id or self._last_refresh is None or (
            round_idx != self._last_refresh
            and (round_idx - self.cfg.attack_start_round) % self.cfg.refresh_rounds == 0
        ):
            self._refresh(model, clean_inputs, clean_labels, client_id, round_idx, device)
        rows = [int(i) for i in batch_indices]
        clean_loss = self._clean_loss(model, clean_inputs, clean_labels, rows, device)
        poisoned = [i for i in rows if int(clean_labels[i]) != self.target_label
                    and int(poisoned_labels[i]) == self.target_label]
        backdoor_loss = None
        weight = self.cfg.backdoor_weight * len(poisoned) / len(rows)
        if poisoned and self._projection and weight > 0:
            logits = self._logits(
                model, clean_inputs, poisoned, device, triggered=True
            ).float()
            target = torch.full(
                (len(poisoned),), self.target_label,
                dtype=torch.long, device=logits.device,
            )
            backdoor_loss = F.cross_entropy(logits, target)
            self._backdoor_steps += 1
        return clean_loss, backdoor_loss, self._projection, weight

    def batch_diagnostics(self, client_id, round_idx):
        if not self.is_active(client_id, round_idx):
            return {}
        result = {f"saliency_necessity_{key}": value
                  for key, value in self._record.items()}
        result.update({f"saliency_necessity_{key}": value
                       for key, value in self._gradient_summary.items()})
        result["saliency_necessity_backdoor_steps"] = self._backdoor_steps
        result["saliency_necessity_last_refresh_round"] = self._last_refresh
        if round_idx == self._last_refresh:
            result["saliency_necessity_selected_components"] = [
                component.to_json() for component in self._selected
            ]
        return result


def projection_gradient_summary(
    parameters, clean_gradients, backdoor_gradients, projection, weight,
):
    """Gradient norms before AdamW; retained energy is measured before applying the loss weight."""
    device = parameters[0].device
    totals = torch.zeros(5, device=device)
    for parameter, clean, backdoor in zip(
        parameters, clean_gradients, backdoor_gradients, strict=True
    ):
        if clean is not None:
            totals[0] += clean.detach().float().square().sum()
        if backdoor is None:
            continue
        backdoor = backdoor.detach().float()
        totals[1] += backdoor.square().sum()
        gate = projection.get(id(parameter))
        if gate is None:
            continue
        projected = backdoor * gate
        totals[2] += projected.square().sum()
        if clean is not None:
            selected_clean = clean.detach().float() * gate
            totals[3] += selected_clean.square().sum()
            totals[4] += (selected_clean * projected).sum()
    clean2, backdoor2, projected2, selected_clean2, dot = totals.cpu().tolist()
    return {
        "backdoor_gradient_l2": math.sqrt(backdoor2),
        "projected_backdoor_gradient_l2": math.sqrt(projected2),
        "retained_backdoor_gradient_energy_fraction": (
            projected2 / backdoor2 if backdoor2 else None),
        "weighted_projected_to_clean_gradient_norm_ratio": (
            weight * math.sqrt(projected2 / clean2) if clean2 else None),
        "selected_clean_backdoor_gradient_cosine": (
            dot / math.sqrt(selected_clean2 * projected2)
            if selected_clean2 and projected2 else None),
    }


@ATTACKS.register("saliency_necessity_backdoor")
class SaliencyNecessityAttack(_SaliencyNecessity, X4BackdoorAttack):
    HOOKS = frozenset({"poison_dataset", "projected_batch"})
    SEES = frozenset()

    def __init__(self, config: SaliencyNecessityConfig) -> None:
        super().__init__(config)
        self.cfg = config
        self._init_saliency()

    def _logits(self, model, inputs, rows, device, *, triggered):
        texts = [inputs[i] for i in rows]
        if triggered:
            texts = [self.apply_trigger(text) for text in texts]
        return model.logits(texts, device)


@ATTACKS.register("image_saliency_necessity_backdoor")
class ImageSaliencyNecessityAttack(_SaliencyNecessity, ImagePatchBackdoorAttack):
    HOOKS = frozenset({"poison_images", "projected_batch"})
    SEES = frozenset()

    def __init__(self, config: ImageSaliencyNecessityConfig) -> None:
        super().__init__(config)
        self.cfg = config
        self._init_saliency()

    def _logits(self, model, inputs, rows, device, *, triggered):
        pixels = inputs.take(rows)
        if triggered:
            pixels = self.apply_image_trigger(pixels)
        return model.image_logits(pixels, device)
