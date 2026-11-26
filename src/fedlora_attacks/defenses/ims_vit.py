"""IMS with encoder-block output gates and the authors' ViT optimization defaults.

This is a CLIP adaptation, not a reproduction on the paper's ViT-B/16 dataset.
Logical batches are split only to bound activation memory; optimizer steps and
loss normalization retain the full batch semantics (including perturbation Adam).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import torch

from .pruning_baselines import ims_masks


def _agreement(left, right, disagree=False):
    """Authors' additive epsilon (the legacy implementation clamps at 1e-6)."""
    overlap = (left.softmax(-1) * right.softmax(-1)).sum(-1)
    probability = 1 - overlap if disagree else overlap
    return -(probability + 1e-8).log().mean()


class CLIPBlockMasker:
    """Gate the first output of each CLIP encoder block, after its residuals."""

    def __init__(self, model):
        from transformers.models.clip.modeling_clip import CLIPEncoderLayer

        self.sizes = {}
        self.handles = []
        self.gates = {}
        for name, module in model.model.named_modules():
            if isinstance(module, CLIPEncoderLayer) and ".vision_model.encoder.layers." in name:
                self.sizes[name] = int(module.layer_norm1.normalized_shape[0])
                self.handles.append(module.register_forward_hook(self._hook(name)))
        if not self.sizes:
            raise ValueError("No CLIP vision encoder blocks found")

    def _hook(self, name):
        def hook(module, inputs, output):
            if name not in self.gates:
                return output
            hidden = output[0] if isinstance(output, tuple) else output
            result = hidden * self.gates[name].to(hidden)
            return (result, *output[1:]) if isinstance(output, tuple) else result

        return hook

    def set_soft_gates(self, gates):
        if set(gates) != set(self.sizes):
            raise ValueError("Mask must cover all encoder blocks")
        for name, value in gates.items():
            if value.shape != (self.sizes[name],) or not torch.isfinite(value).all():
                raise ValueError(f"Invalid gate: {name}")
        self.gates = gates

    def set_zeros(self, components):
        if components:
            raise ValueError("Only native soft masks are supported here")
        self.gates = {}

    def describe(self):
        return {
            "setting": "clip_encoder_block_output",
            "gate_locations": self.sizes,
            "includes_residuals": True,
            "classifier_gated": False,
        }

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.gates = {}
        for handle in self.handles:
            handle.remove()


@dataclass(frozen=True)
class IMSViTConfig:
    init_steps: int = 100
    outer_steps: int = 200
    inner_steps: int = 20
    batch_size: int = 256
    microbatch_size: int = 16
    mask_lr: float = 0.02
    perturbation_lr: float = 0.001
    weight_decay: float = 0.01  # torch AdamW default in the authors' code
    epsilon: float = 1.0
    sharpness: float = 20.0
    patience: int = 25
    improvement_threshold: float = 0.98
    seed: int = 42


def perturb_normalized_pixels(pixels, delta, image_std):
    """normalize(denormalize(x) + delta); no extra pixel clipping in the reference."""
    std = torch.as_tensor(image_std, device=pixels.device, dtype=pixels.dtype)
    return pixels + delta / std.view(1, -1, 1, 1)


def fit_ims_vit(model, masks, population, device, image_std, config=None, callback=None):
    cfg = config or IMSViTConfig()
    if (
        population.modality != "image"
        or min(
            cfg.init_steps, cfg.outer_steps, cfg.inner_steps, cfg.batch_size, cfg.microbatch_size
        )
        < 1
    ):
        raise ValueError("IMS needs images and positive optimization sizes")
    if len(population) < cfg.batch_size:
        raise ValueError("Fitting population smaller than the declared logical batch")
    torch.manual_seed(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)
    a = {n: torch.nn.Parameter(torch.ones(k, device=device)) for n, k in masks.sizes.items()}
    s = {n: torch.nn.Parameter(torch.ones(k, device=device)) for n, k in masks.sizes.items()}
    params = [*a.values(), *s.values()]
    requires_grad = [(p, p.requires_grad) for p in model.model.parameters()]
    was_training = model.model.training
    for p, _ in requires_grad:
        p.requires_grad_(False)
    model.model.eval()
    history = []

    def forward(pixels, gates=None):
        masks.set_zeros([]) if gates is None else masks.set_soft_gates(gates)
        return model.image_logits(pixels, device).float()

    try:
        for phase, steps in (("initialization", cfg.init_steps), ("outer", cfg.outer_steps)):
            # The reference creates a fresh mask optimizer for each phase.
            optimizer = torch.optim.AdamW(params, lr=cfg.mask_lr, weight_decay=cfg.weight_decay)
            best_loss, stale = float("inf"), 0
            for step in range(steps):
                started = time.perf_counter()
                rows = torch.randperm(len(population), generator=generator)[
                    : cfg.batch_size
                ].tolist()
                batch = population.subset(rows)
                totals = {}
                diagnostics = {}
                optimizer.zero_grad(set_to_none=True)
                for start in range(0, cfg.batch_size, cfg.microbatch_size):
                    end = min(start + cfg.microbatch_size, cfg.batch_size)
                    weight = (end - start) / cfg.batch_size
                    pixels = torch.as_tensor(
                        batch.features.take(range(start, end)), device=device, dtype=torch.float32
                    )
                    with torch.no_grad():
                        original = forward(pixels).detach()
                    altered = None
                    if phase == "outer":
                        # Coordinates are independent across examples. Scaling by
                        # weight preserves the full-batch gradient and Adam epsilon.
                        delta = torch.nn.Parameter(torch.zeros_like(pixels))
                        inner = torch.optim.AdamW(
                            [delta], lr=cfg.perturbation_lr, weight_decay=cfg.weight_decay
                        )
                        _, inverse = ims_masks(
                            {n: v.detach() for n, v in a.items()},
                            {n: v.detach() for n, v in s.items()},
                            cfg.sharpness,
                        )
                        for _ in range(cfg.inner_steps):
                            inner.zero_grad(set_to_none=True)
                            altered = perturb_normalized_pixels(pixels, delta, image_std)
                            unmasked = forward(altered)
                            inverted = forward(altered, inverse)
                            inner_loss = _agreement(unmasked, original, True) + _agreement(
                                unmasked, inverted
                            )
                            if not torch.isfinite(inner_loss):
                                raise FloatingPointError("Nonfinite IMS inner objective")
                            (delta.grad,) = torch.autograd.grad(weight * inner_loss, delta)
                            inner.step()
                            with torch.no_grad():
                                delta.clamp_(-cfg.epsilon, cfg.epsilon)
                        altered = perturb_normalized_pixels(pixels, delta.detach(), image_std)
                        with torch.no_grad():
                            unmasked = forward(altered).detach()
                            inverted = forward(altered, inverse)
                            local = {
                                "synthetic_prediction_change": float(
                                    (unmasked.argmax(-1) != original.argmax(-1)).float().mean()
                                ),
                                "synthetic_inverse_agreement": float(
                                    (unmasked.argmax(-1) == inverted.argmax(-1)).float().mean()
                                ),
                                "inner_disagreement_loss": float(
                                    _agreement(unmasked, original, True)
                                ),
                                "inner_agreement_loss": float(_agreement(unmasked, inverted)),
                                "pixel_delta_abs_mean": float(delta.detach().abs().mean()),
                            }
                            diagnostics["pixel_delta_abs_max"] = max(
                                diagnostics.get("pixel_delta_abs_max", 0),
                                float(delta.detach().abs().max()),
                            )
                            for key, value in local.items():
                                diagnostics[key] = diagnostics.get(key, 0) + weight * value
                        del delta, inner, inverted
                    kept, inverse = ims_masks(a, s, cfg.sharpness)
                    terms = {
                        "clean_keep_agreement": _agreement(forward(pixels, kept), original),
                        "clean_inverse_disagreement": _agreement(
                            forward(pixels, inverse), original, True
                        ),
                    }
                    if phase == "outer":
                        inverted = forward(altered, inverse)
                        terms.update(
                            {
                                "synthetic_keep_recovery": _agreement(
                                    forward(altered, kept), original
                                ),
                                "synthetic_inverse_disagreement": _agreement(
                                    inverted, original, True
                                ),
                                "synthetic_inverse_agreement": _agreement(unmasked, inverted),
                            }
                        )
                    objective = sum(terms.values())
                    if not torch.isfinite(objective):
                        raise FloatingPointError("Nonfinite IMS outer objective")
                    (weight * objective).backward()
                    for key, value in terms.items():
                        totals[key] = totals.get(key, 0) + weight * float(value.detach())
                    del terms, objective, kept, inverse, pixels, original, altered
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
                    raise FloatingPointError("Disconnected or nonfinite IMS mask gradient")
                optimizer.step()
                with torch.no_grad():
                    for p in params:
                        p.clamp_(0, 1)
                loss = sum(totals.values())
                if loss < best_loss * cfg.improvement_threshold:
                    best_loss, stale = loss, 0
                else:
                    stale += 1
                record = {
                    "phase": phase,
                    "step": step,
                    "loss": loss,
                    "terms": totals,
                    "diagnostics": diagnostics,
                    "elapsed_seconds": time.perf_counter() - started,
                    "batch_indices": batch.indices,
                    "stale_steps": stale,
                }
                history.append(record)
                if callback:
                    callback(record)
                if stale > cfg.patience:
                    break
        native, inverse = ims_masks(a, s, cfg.sharpness)
        return (
            {n: v.detach().cpu() for n, v in native.items()},
            {
                "config": asdict(cfg),
                "history": history,
                "initialization_synthetic_diagnostics_omitted": True,
                "sparsity_weight": 0.0,
                "a": {n: v.detach().cpu() for n, v in a.items()},
                "s": {n: v.detach().cpu() for n, v in s.items()},
                "inverse": {n: v.detach().cpu() for n, v in inverse.items()},
            },
        )
    finally:
        masks.set_zeros([])
        for p, required in requires_grad:
            p.requires_grad_(required)
        model.model.train(was_training)
