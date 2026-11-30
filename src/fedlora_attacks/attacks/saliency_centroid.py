"""Independent channel-restriction and target-centroid patch ablations for CLIP.

Patch values live in raw RGB coordinates; inputs already have CLIP normalization.
The patch is shared across attacking clients, optimized on one private shard per
round, and saved with checkpoints. Model training always uses paired clean and
triggered losses, irrespective of the two ablation switches.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch

from ..models.clip_head import CLIPZeroShotClassifier
from .base import ATTACKS
from .gradient_masks import topk_clean_gradient_mask
from .saliency_necessity import ImageSaliencyNecessityAttack, ImageSaliencyNecessityConfig


@dataclass
class ImageSaliencyCentroidConfig(ImageSaliencyNecessityConfig):
    name: str = "image_saliency_centroid_backdoor"
    patch_value: float = 0.5
    refresh_rounds: int = 1
    restrict_channels: bool = True
    optimize_trigger: bool = True
    restriction_mode: str = "channels"
    gradient_topk_percent: float = 10.0
    representation_layer: str = "image_embedding"
    trigger_steps: int = 100
    trigger_lr: float = 0.01
    trigger_batch_size: int = 64
    trigger_min: float = 0.0
    trigger_max: float = 1.0
    # Must match the image processor producing the cached input tensors.
    pixel_mean: tuple[float, ...] = (0.48145466, 0.4578275, 0.40821073)
    pixel_std: tuple[float, ...] = (0.26862954, 0.26130258, 0.27577711)


@ATTACKS.register("image_saliency_centroid_backdoor")
class ImageSaliencyCentroidAttack(ImageSaliencyNecessityAttack):
    HOOKS = frozenset({"prepare_round", "poison_images", "projected_batch"})
    SEES = frozenset({"global_adapters", "global_head", "client_id", "round_idx"})

    def __init__(self, config: ImageSaliencyCentroidConfig):
        super().__init__(config)
        if (not isinstance(config.restrict_channels, bool)
                or not isinstance(config.optimize_trigger, bool)):
            raise ValueError("ablation switches must be booleans")
        if config.restriction_mode not in ("channels", "clean_gradient"):
            raise ValueError("restriction_mode must be channels or clean_gradient")
        if (isinstance(config.gradient_topk_percent, bool)
                or not math.isfinite(config.gradient_topk_percent)
                or not 0 < config.gradient_topk_percent <= 100):
            raise ValueError("gradient_topk_percent must be finite and in (0, 100]")
        if config.refresh_rounds != 1:
            raise ValueError("centroid ablations refresh channel selection every active round")
        if config.trigger_steps < 1 or config.trigger_batch_size < 1:
            raise ValueError("trigger_steps and trigger_batch_size must be positive")
        if not math.isfinite(config.trigger_lr) or config.trigger_lr <= 0:
            raise ValueError("trigger_lr must be positive and finite")
        if not (0 <= config.trigger_min < config.trigger_max <= 1
                and config.trigger_min <= config.patch_value <= config.trigger_max):
            raise ValueError("raw RGB trigger bounds must lie in [0, 1] and contain patch_value")
        if (len(config.pixel_mean) != 3 or len(config.pixel_std) != 3
                or not all(math.isfinite(x) for x in (*config.pixel_mean, *config.pixel_std))
                or min(config.pixel_std) <= 0):
            raise ValueError("pixel_mean/pixel_std must define finite RGB normalization")
        if not config.representation_layer:
            raise ValueError("representation_layer must be nonempty")
        self.patch = torch.full((3, config.patch_size, config.patch_size), config.patch_value)
        self.prepared_round = -1
        self.diagnostics: dict = {}
        self._gradient_mask_steps = 0

    @property
    def _uses_gradient_restriction(self):
        return self.cfg.restrict_channels and self.cfg.restriction_mode == "clean_gradient"

    def _refresh(self, model, inputs, labels, client_id, round_idx, device):
        if not self._uses_gradient_restriction:
            return super()._refresh(model, inputs, labels, client_id, round_idx, device)
        # Provisional support permits constructing the backdoor loss. The actual
        # mask is built from this minibatch's clean gradients in the client loop.
        self._projection = {id(p): torch.ones_like(p, dtype=torch.bool)
                            for p in model.model.parameters() if p.requires_grad}
        self._selected = ()
        self._record = {"projection_version": 3, "status": "awaiting_clean_gradients",
                        "selection_unit": "scalar_parameter"}
        self._client, self._last_refresh = client_id, round_idx
        self._backdoor_steps, self._gradient_mask_steps = 0, 0
        self._gradient_summary = {}

    def projection_from_clean_gradients(self, parameters, clean_gradients):
        if self._uses_gradient_restriction:
            self._projection, summary = topk_clean_gradient_mask(
                parameters, clean_gradients, self.cfg.gradient_topk_percent)
            self._record.update(summary, status="selected_from_clean_gradients")
            self._gradient_mask_steps += 1
        return self._projection

    def _region(self, shape):
        if len(shape) not in (3, 4) or shape[-3] != 3:
            raise ValueError("centroid attack requires RGB image tensors")
        if self.cfg.patch_size > min(shape[-2:]):
            raise ValueError("patch_size exceeds image dimensions")
        return slice(-self.cfg.patch_size, None), slice(-self.cfg.patch_size, None)

    def stamp_tensor(self, pixels, patch):
        """Overwrite the fixed region, differentiably normalizing raw RGB patch values."""
        rows, cols = self._region(pixels.shape)
        mean = patch.new_tensor(self.cfg.pixel_mean)[:, None, None]
        std = patch.new_tensor(self.cfg.pixel_std)[:, None, None]
        result = pixels.float().clone()
        result[..., rows, cols] = ((patch - mean) / std).to(result)
        return result

    def apply_image_trigger(self, pixels):
        tensor = torch.as_tensor(np.asarray(pixels), dtype=torch.float32)
        return self.stamp_tensor(tensor, self.patch).numpy()

    def _representation(self, model, pixels, device):
        pixels = torch.as_tensor(pixels, device=device)
        if self.cfg.representation_layer == "image_embedding":
            classifiers = [m for m in model.model.modules()
                           if isinstance(m, CLIPZeroShotClassifier)]
            if len(classifiers) != 1:
                raise ValueError("image_embedding requires one CLIP classifier")
            dtype = getattr(model, "amp_dtype", None)
            with torch.autocast(device_type=pixels.device.type, dtype=dtype or torch.bfloat16,
                                enabled=dtype is not None):
                value = classifiers[0].image_features(pixels)
        else:
            module = dict(model.model.named_modules()).get(self.cfg.representation_layer)
            if module is None:
                raise ValueError(f"unknown representation layer: {self.cfg.representation_layer}")
            captured = []
            handle = module.register_forward_hook(lambda _m, _i, output: captured.append(output))
            try:
                model.image_logits(pixels, device)
            finally:
                handle.remove()
            if len(captured) != 1:
                raise ValueError("representation layer must execute exactly once per forward")
            value = captured[0]
            if isinstance(value, tuple):
                value = value[0]
            if not isinstance(value, torch.Tensor) or value.ndim not in (2, 3):
                raise ValueError(
                    "representation must be (batch, features) or (batch, tokens, features)")
            if value.ndim == 3:
                value = value[:, 0]  # CLIP's CLS token for intermediate sequence representations.
        value = value.float()
        if not torch.isfinite(value).all():
            raise FloatingPointError("nonfinite centroid representation")
        return value

    def _centroid(self, model, images, rows, device):
        total = None
        with torch.no_grad():
            for start in range(0, len(rows), self.cfg.trigger_batch_size):
                batch = rows[start:start + self.cfg.trigger_batch_size]
                features = self._representation(model, images.take(batch), device)
                part = features.sum(dim=0)
                total = part if total is None else total + part
        return (total / len(rows)).detach()

    def _patch_loss(self, model, pixels, patch, centroid, device):
        features = self._representation(model, self.stamp_tensor(pixels, patch), device)
        # Mean over examples of the squared Euclidean distance, not mean over coordinates.
        return (features - centroid).square().sum(dim=-1).mean()

    def prepare_round(self, model, images, labels, client_id, round_idx, device, rng):
        if not self.is_active(client_id, round_idx) or self.prepared_round == round_idx:
            return
        if images is None or not labels or len(images) != len(labels):
            raise ValueError("centroid preparation needs a nonempty private image shard")
        self._region(images.take([0]).shape)
        targets = [i for i, y in enumerate(labels) if int(y) == self.target_label]
        others = [i for i, y in enumerate(labels) if int(y) != self.target_label]
        if self.cfg.optimize_trigger and (not targets or not others):
            raise ValueError(
                "centroid optimization needs local target-class and non-target examples")
        modes = [(m, m.training) for m in model.model.modules()]
        flags = [(p, p.requires_grad) for p in model.model.parameters()]
        try:
            # Select clean-important coordinates before optimizing the trigger.
            if self.cfg.restrict_channels:
                self._refresh(model, images, labels, client_id, round_idx, device)
            model.model.eval()
            for p, _ in flags:
                p.requires_grad_(False)
            diagnostics = {"centroid_prepared_round": int(round_idx),
                           "centroid_source_client": int(client_id),
                           "centroid_target_count": len(targets),
                           "centroid_trigger_steps": 0}
            if self.cfg.optimize_trigger:
                centroid = self._centroid(model, images, targets, device)
                patch = torch.nn.Parameter(self.patch.to(device).clone())
                optimizer = torch.optim.Adam([patch], lr=self.cfg.trigger_lr)
                # Compare on the same non-target probe, independent of optimization RNG.
                probe_rows = others[:self.cfg.trigger_batch_size]
                probe = torch.as_tensor(images.take(probe_rows), device=device, dtype=torch.float32)
                with torch.no_grad():
                    initial = float(self._patch_loss(model, probe, patch, centroid, device))
                for _ in range(self.cfg.trigger_steps):
                    rows = rng.choice(others, size=min(len(others), self.cfg.trigger_batch_size),
                                      replace=False)
                    pixels = torch.as_tensor(images.take(rows), device=device, dtype=torch.float32)
                    optimizer.zero_grad(set_to_none=True)
                    loss = self._patch_loss(model, pixels, patch, centroid, device)
                    (gradient,) = torch.autograd.grad(loss, patch)
                    if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
                        raise FloatingPointError("nonfinite centroid patch loss or gradient")
                    patch.grad = gradient
                    optimizer.step()
                    with torch.no_grad():
                        patch.clamp_(self.cfg.trigger_min, self.cfg.trigger_max)
                with torch.no_grad():
                    final = float(self._patch_loss(model, probe, patch, centroid, device))
                self.patch = patch.detach().cpu().contiguous().clone()
                diagnostics.update(centroid_initial_distance=initial, centroid_final_distance=final,
                                   centroid_trigger_steps=self.cfg.trigger_steps)
            self.diagnostics = diagnostics
            self.prepared_round = int(round_idx)
        finally:
            for p, flag in flags:
                p.requires_grad_(flag)
            for module, training in modes:
                module.training = training

    def poison_images(self, images, labels, client_id, round_idx, rng):
        if self.is_active(client_id, round_idx) and self.prepared_round != round_idx:
            raise RuntimeError("centroid attack requires round preparation before training")
        return super().poison_images(images, labels, client_id, round_idx, rng)

    def projected_batch(self, model, client_id, round_idx, clean_inputs, clean_labels,
                        poisoned_labels, batch_indices, device):
        if self.prepared_round != round_idx:
            raise RuntimeError("centroid attack requires round preparation before training")
        if not self.cfg.restrict_channels:
            # All trainable coordinates, including A and the head, may learn the backdoor.
            if self._client != client_id or self._last_refresh != round_idx:
                self._gradient_summary = {}
                self._backdoor_steps = 0
            self._projection = {id(p): torch.ones_like(p, dtype=torch.bool)
                                for p in model.model.parameters() if p.requires_grad}
            self._client, self._last_refresh = client_id, round_idx
        return super().projected_batch(model, client_id, round_idx, clean_inputs, clean_labels,
                                       poisoned_labels, batch_indices, device)

    def batch_diagnostics(self, client_id, round_idx):
        if not self.is_malicious(client_id):
            return {}
        result = (super().batch_diagnostics(client_id, round_idx)
                  if self.cfg.restrict_channels else {})
        if not self.cfg.restrict_channels:
            result.update({f"saliency_necessity_{key}": value
                           for key, value in self._gradient_summary.items()})
        return {**result, **self.diagnostics,
                "centroid_restrict_channels": self.cfg.restrict_channels,
                "centroid_optimize_trigger": self.cfg.optimize_trigger,
                "centroid_restriction_mode": (
                    self.cfg.restriction_mode if self.cfg.restrict_channels else "none"),
                "centroid_gradient_mask_steps": self._gradient_mask_steps,
                "centroid_representation_layer": self.cfg.representation_layer,
                "centroid_patch_sha256": hashlib.sha256(self.patch.numpy().tobytes()).hexdigest(),
                "centroid_patch_min_raw": float(self.patch.min()),
                "centroid_patch_max_raw": float(self.patch.max())}

    def _signature(self):
        signature = {"target_label": self.target_label, "patch_size": self.cfg.patch_size,
                "restrict_channels": self.cfg.restrict_channels,
                "optimize_trigger": self.cfg.optimize_trigger,
                "representation_layer": self.cfg.representation_layer,
                "pixel_mean": list(self.cfg.pixel_mean), "pixel_std": list(self.cfg.pixel_std),
                "trigger_min": self.cfg.trigger_min, "trigger_max": self.cfg.trigger_max}
        # Preserve compatibility with the original channel-based checkpoints.
        if self.cfg.restriction_mode != "channels":
            signature.update(restriction_mode=self.cfg.restriction_mode,
                             gradient_topk_percent=self.cfg.gradient_topk_percent)
        return signature

    def state_dict(self):
        return {"format_version": 1, "signature": self._signature(), "patch": self.patch.clone(),
                "prepared_round": self.prepared_round, "diagnostics": dict(self.diagnostics)}

    def load_state_dict(self, state):
        if state.get("format_version") != 1 or state.get("signature") != self._signature():
            raise ValueError("centroid checkpoint state does not match attack configuration")
        patch = state.get("patch")
        if (not isinstance(patch, torch.Tensor) or patch.shape != self.patch.shape
                or not torch.isfinite(patch).all()
                or (patch < self.cfg.trigger_min).any() or (patch > self.cfg.trigger_max).any()):
            raise ValueError("invalid checkpoint RGB patch")
        self.patch = patch.detach().cpu().float().contiguous().clone()
        self.prepared_round = int(state["prepared_round"])
        self.diagnostics = dict(state["diagnostics"])
        # Coordinate masks contain process-local parameter identities; rebuild on the next batch.
        self._projection, self._selected = {}, ()
        self._client, self._last_refresh = None, None
        self._record, self._backdoor_steps = {}, 0
        self._gradient_summary = {}
        self._gradient_mask_steps = 0
