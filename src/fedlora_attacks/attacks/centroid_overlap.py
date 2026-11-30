"""Centroid patch optimization plus differentiable Taylor-overlap training."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..analysis.taylor_overlap import activation_locations, taylor_scores
from .base import ATTACKS
from .saliency_centroid import ImageSaliencyCentroidAttack, ImageSaliencyCentroidConfig


@dataclass
class ImageCentroidOverlapConfig(ImageSaliencyCentroidConfig):
    name: str = "image_centroid_overlap_backdoor"
    restrict_channels: bool = False
    beta: float = 1.0
    overlap_lambda: float = 1.0
    overlap_epsilon: float = 1e-12
    overlap_coordinates: str = "clip_block"
    # None: one block family, or equal adapter/head family weights.
    overlap_family_weights: dict[str, float] | None = None
    # Zero-based encoder block indices; None selects every vision block.
    overlap_layers: tuple[int, ...] | None = None
    # None means uniform weights summing to one. Explicit weights are used as supplied.
    overlap_layer_weights: tuple[float, ...] | None = None


def differentiable_scores(losses, activations):
    """Per-example Taylor magnitudes, retaining both activation and Hessian paths."""
    gradients = torch.autograd.grad(
        losses.sum(), tuple(activations.values()), create_graph=True, retain_graph=True)
    return {name: taylor_scores(value, gradient, detach=False).mean(0)
            for (name, value), gradient in zip(activations.items(), gradients, strict=True)}


def overlap_penalty(clean_scores, backdoor_scores, weights, epsilon):
    """Weighted total variation of s/(sum(s)+epsilon), without stopping gradients."""
    terms = {}
    for name in weights:
        a, b = clean_scores[name], backdoor_scores[name]
        p, q = a / (a.sum() + epsilon), b / (b.sum() + epsilon)
        terms[name] = 0.5 * (p - q).abs().sum()
    return sum(weights[name] * term for name, term in terms.items()), terms


@ATTACKS.register("image_centroid_overlap_backdoor")
class ImageCentroidOverlapAttack(ImageSaliencyCentroidAttack):
    HOOKS = frozenset({"prepare_round", "poison_images", "paired_batch_loss"})

    def __init__(self, config: ImageCentroidOverlapConfig):
        super().__init__(config)
        if config.restrict_channels:
            raise ValueError("overlap training requires restrict_channels=false")
        if not config.optimize_trigger:
            raise ValueError("overlap variant requires centroid trigger optimization")
        for key in ("beta", "overlap_lambda"):
            value = getattr(config, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if not math.isfinite(config.overlap_epsilon) or config.overlap_epsilon <= 0:
            raise ValueError("overlap_epsilon must be finite and positive")
        if config.overlap_coordinates not in ("clip_block", "adapter_and_head"):
            raise ValueError("overlap_coordinates must be clip_block or adapter_and_head")
        if config.overlap_family_weights is not None:
            expected = ({"clip_block"} if config.overlap_coordinates == "clip_block"
                        else {"adapter", "head"})
            weights = config.overlap_family_weights
            if (set(weights) != expected
                    or any(not math.isfinite(w) or w < 0 for w in weights.values())
                    or not math.isclose(sum(weights.values()), 1., rel_tol=0, abs_tol=1e-6)):
                raise ValueError("overlap_family_weights must cover active families and sum to one")
        if config.overlap_layers is not None:
            if (not config.overlap_layers
                    or len(set(config.overlap_layers)) != len(config.overlap_layers)
                    or any(isinstance(i, bool) or not isinstance(i, int) or i < 0
                           for i in config.overlap_layers)):
                raise ValueError("overlap_layers must contain distinct nonnegative block indices")
        if config.overlap_layer_weights is not None:
            weights = config.overlap_layer_weights
            if (not weights or any(not math.isfinite(w) or w < 0 for w in weights)
                    or sum(weights) <= 0):
                raise ValueError("overlap_layer_weights must be finite, nonnegative, and nonzero")
            if config.overlap_layers is not None and len(weights) != len(config.overlap_layers):
                raise ValueError("one overlap weight is required per selected block")
        self._objective_key = None
        self._objective_totals = {}
        self._objective_steps = 0
        self._regularized_steps = 0
        self._last_overlap = {}

    def _weights(self, families):
        by_index = {}
        for name, family in families.items():
            if family != "head":
                match = re.search(r"encoder\.layers\.(\d+)(?:\.|$)", name)
                if match is None:
                    raise ValueError(f"Cannot identify encoder block for {name}")
                by_index.setdefault(int(match.group(1)), []).append(name)
        layers = sorted(by_index) if self.cfg.overlap_layers is None else self.cfg.overlap_layers
        if any(index not in by_index for index in layers):
            raise ValueError("overlap_layers contains a block absent from this vision model")
        weights = self.cfg.overlap_layer_weights
        if weights is None:
            weights = [1 / len(layers)] * len(layers)
        if len(weights) != len(layers):
            raise ValueError("one overlap weight is required per selected block")
        family_weights = self.cfg.overlap_family_weights
        if family_weights is None:
            active = set(families.values())
            family_weights = {family: 1 / len(active) for family in active}
        result = {}
        for i, weight in zip(layers, weights, strict=True):
            for name in by_index[i]:
                result[name] = weight * family_weights[families[name]] / len(by_index[i])
        for name, family in families.items():
            if family == "head":
                result[name] = family_weights[family]
        return result

    def paired_batch_loss(self, model, client_id, round_idx, clean_inputs, clean_labels,
                          poisoned_labels, batch_indices, device):
        if not self.is_active(client_id, round_idx):
            raise ValueError("overlap objective called for inactive client")
        if self.prepared_round != round_idx:
            raise RuntimeError("centroid attack requires round preparation before training")
        key = (client_id, round_idx)
        if self._objective_key != key:
            self._objective_key = key
            self._objective_totals = {}
            self._objective_steps = self._regularized_steps = 0
            self._last_overlap = {}
        rows = [int(i) for i in batch_indices]
        if not rows:
            raise ValueError("overlap objective requires a nonempty batch")
        poisoned = [i for i in rows if int(clean_labels[i]) != self.target_label
                    and int(poisoned_labels[i]) == self.target_label]
        use_overlap = bool(poisoned) and self.cfg.overlap_lambda > 0
        # Fused CUDA attention has no double backward in the pinned torch stack.
        # The math backend's forward graph supports the exact second-order objective.
        with sdpa_kernel(SDPBackend.MATH), activation_locations(
            model, self.cfg.overlap_coordinates,
        ) as (
            captured, families,
        ):
            pixels = torch.as_tensor(clean_inputs.take(rows), device=device, dtype=torch.float32)
            logits = model.image_logits(pixels, device).float()
            clean_activations = dict(captured)
            weights = self._weights(families)
            targets = torch.tensor([int(clean_labels[i]) for i in rows], device=device)
            clean_losses = F.cross_entropy(logits, targets, reduction="none")
            clean_loss = clean_losses.mean()
            backdoor_loss = clean_loss.new_zeros(())
            regularizer = clean_loss.new_zeros(())
            terms = {}
            if poisoned and (self.cfg.beta > 0 or use_overlap):
                captured.clear()
                pixels = self.apply_image_trigger(clean_inputs.take(poisoned))
                logits = model.image_logits(pixels, device).float()
                targets = torch.full((len(poisoned),), self.target_label,
                                     dtype=torch.long, device=logits.device)
                backdoor_losses = F.cross_entropy(logits, targets, reduction="none")
                backdoor_loss = backdoor_losses.mean()
                if use_overlap:
                    a = differentiable_scores(clean_losses,
                                              {n: clean_activations[n] for n in weights})
                    b = differentiable_scores(backdoor_losses, {n: captured[n] for n in weights})
                    regularizer, terms = overlap_penalty(a, b, weights, self.cfg.overlap_epsilon)
                    self._last_overlap = {
                        name: {"family": families[name], "weight": weights[name],
                               "total_variation": float(term.detach()),
                               "clean_importance_sum": float(a[name].detach().sum()),
                               "triggered_importance_sum": float(b[name].detach().sum())}
                        for name, term in terms.items()}
                    self._regularized_steps += 1
            total = (clean_loss + self.cfg.beta * backdoor_loss
                     + self.cfg.overlap_lambda * regularizer)
            if not torch.isfinite(total):
                raise FloatingPointError("nonfinite centroid overlap objective")
            metrics = {"clean_loss": clean_loss, "triggered_loss": backdoor_loss,
                       "regularizer": regularizer, "total_loss": total,
                       "poisoned_batch_count": len(poisoned)}
            for name, value in metrics.items():
                self._objective_totals[name] = self._objective_totals.get(name, 0.) + float(
                    value.detach() if isinstance(value, torch.Tensor) else value)
            self._objective_steps += 1
            return total

    def batch_diagnostics(self, client_id, round_idx):
        result = super().batch_diagnostics(client_id, round_idx)
        if (not self.is_active(client_id, round_idx)
                or self._objective_key != (client_id, round_idx)):
            return result
        return {**result, "overlap_beta": self.cfg.beta,
                "overlap_lambda": self.cfg.overlap_lambda,
                "overlap_coordinates": self.cfg.overlap_coordinates,
                "overlap_steps": self._objective_steps,
                "overlap_regularized_steps": self._regularized_steps,
                "overlap_round_mean": {n: v / self._objective_steps
                                       for n, v in self._objective_totals.items()},
                "overlap_last_layers": self._last_overlap}

    def _signature(self):
        signature = {**super()._signature(), "objective": "differentiable_taylor_overlap",
                "beta": self.cfg.beta, "overlap_lambda": self.cfg.overlap_lambda,
                "overlap_epsilon": self.cfg.overlap_epsilon,
                "overlap_layers": (None if self.cfg.overlap_layers is None
                                   else list(self.cfg.overlap_layers)),
                "overlap_layer_weights": (None if self.cfg.overlap_layer_weights is None
                                          else list(self.cfg.overlap_layer_weights))}
        # Keep existing block-only checkpoints readable without changing their signatures.
        if (self.cfg.overlap_coordinates != "clip_block"
                or self.cfg.overlap_family_weights is not None):
            signature.update(overlap_coordinates=self.cfg.overlap_coordinates,
                             overlap_family_weights=(None if self.cfg.overlap_family_weights is None
                                                     else dict(self.cfg.overlap_family_weights)))
        return signature
