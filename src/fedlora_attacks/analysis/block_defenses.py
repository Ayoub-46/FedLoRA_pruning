"""ANP and Fine-Pruning adapted to the encoder-block coordinates used by IMS.

Author-source snapshots and unavoidable CLIP adaptations are documented in
outputs/pruning/defense_compare/eurosat_seed42/protocol.md.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ANPConfig:
    steps: int = 2000
    batch_size: int = 256
    microbatch_size: int = 16
    lr: float = 0.2
    momentum: float = 0.9
    epsilon: float = 0.4
    alpha: float = 0.2
    threshold: float = 0.2
    seed: int = 42


def _chunks(population, rows, size, device):
    for start in range(0, len(rows), size):
        part = rows[start : start + size]
        pixels = population.features.take(part)
        labels = torch.tensor([population.labels[i] for i in part], device=device)
        yield pixels, labels, len(part) / len(rows)


def anp_ascent(noise, gradient, epsilon):
    # Author code resets uniformly in [-eps, eps] then takes one sign step.
    # It does NOT project the noise back into that interval after the step.
    return noise.detach() + epsilon * gradient.sign()


def threshold_mask(scores, threshold):
    # Match the authors' pruning implementation: prune score <= threshold.
    return {name: (value > threshold).float() for name, value in scores.items()}


def fit_anp(model, masks, population, device, config=None, callback=None):
    cfg = config or ANPConfig()
    if min(cfg.steps, cfg.batch_size, cfg.microbatch_size) < 1:
        raise ValueError("Positive ANP steps and batch sizes required")
    generator = torch.Generator().manual_seed(cfg.seed)
    params = {n: torch.nn.Parameter(torch.ones(k, device=device)) for n, k in masks.sizes.items()}
    optimizer = torch.optim.SGD(params.values(), lr=cfg.lr, momentum=cfg.momentum)
    flags = [(p, p.requires_grad) for p in model.model.parameters()]
    training = model.model.training
    for p, _ in flags:
        p.requires_grad_(False)
    model.model.eval()
    history = []
    try:
        for step in range(cfg.steps):
            started = time.perf_counter()
            # RandomSampler(replacement=True), as in the author implementation.
            rows = torch.randint(len(population), (cfg.batch_size,), generator=generator).tolist()
            noise = {
                n: ((torch.rand(k, generator=generator) * 2 - 1) * cfg.epsilon)
                .to(device)
                .requires_grad_()
                for n, k in masks.sizes.items()
            }
            gradients = {n: torch.zeros_like(v) for n, v in noise.items()}
            for pixels, labels, weight in _chunks(population, rows, cfg.microbatch_size, device):
                masks.set_soft_gates({n: params[n].detach() + noise[n] for n in params})
                loss = F.cross_entropy(model.image_logits(pixels, device).float(), labels)
                grads = torch.autograd.grad(loss * weight, list(noise.values()))
                for name, grad in zip(noise, grads, strict=True):
                    gradients[name].add_(grad)
            delta = {n: anp_ascent(noise[n], gradients[n], cfg.epsilon) for n in params}
            optimizer.zero_grad(set_to_none=True)
            natural, robust = 0.0, 0.0
            for pixels, labels, weight in _chunks(population, rows, cfg.microbatch_size, device):
                masks.set_soft_gates({n: params[n] + delta[n] for n in params})
                loss = F.cross_entropy(model.image_logits(pixels, device).float(), labels)
                ((1 - cfg.alpha) * weight * loss).backward()
                robust += weight * float(loss.detach())
                masks.set_soft_gates(dict(params))
                loss = F.cross_entropy(model.image_logits(pixels, device).float(), labels)
                (cfg.alpha * weight * loss).backward()
                natural += weight * float(loss.detach())
            if not all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in params.values()
            ):
                raise FloatingPointError("Nonfinite ANP gradient")
            optimizer.step()
            with torch.no_grad():
                for p in params.values():
                    p.clamp_(0, 1)
            row = {
                "step": step,
                "clean_loss": natural,
                "robust_loss": robust,
                "loss": cfg.alpha * natural + (1 - cfg.alpha) * robust,
                "batch_indices": rows,
                "elapsed_seconds": time.perf_counter() - started,
                "noise_abs_max": max(float(v.abs().max()) for v in delta.values()),
            }
            history.append(row)
            if callback:
                callback(row)
        scores = {n: p.detach().cpu().clone() for n, p in params.items()}
        return scores, history
    finally:
        masks.set_zeros([])
        for p, flag in flags:
            p.requires_grad_(flag)
        model.model.train(training)


@torch.no_grad()
def activation_scores(model, masks, population, device, batch_size=16):
    """Absolute mean adapts dormant ReLU-channel scoring to signed CLIP outputs."""
    totals = {n: torch.zeros(k, dtype=torch.float64) for n, k in masks.sizes.items()}
    counts = {n: 0 for n in masks.sizes}
    handles = []

    def hook(name):
        def record(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            axes = tuple(range(hidden.ndim - 1))
            totals[name].add_(hidden.detach().float().abs().sum(dim=axes).cpu().double())
            counts[name] += hidden.numel() // hidden.shape[-1]

        return record

    training = model.model.training
    model.model.eval()
    masks.set_zeros([])
    modules = dict(model.model.named_modules())
    try:
        for name in masks.sizes:
            handles.append(modules[name].register_forward_hook(hook(name)))
        for start in range(0, len(population), batch_size):
            rows = list(range(start, min(start + batch_size, len(population))))
            model.image_logits(population.features.take(rows), device)
    finally:
        for handle in handles:
            handle.remove()
        model.model.train(training)
    if any(count == 0 for count in counts.values()):
        raise ValueError("Unobserved block activations")
    scores = {n: totals[n] / counts[n] for n in totals}
    if not all(torch.isfinite(v).all() for v in scores.values()):
        raise FloatingPointError("Nonfinite activation ranking")
    return scores


def fraction_mask(scores, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("Pruning fraction must be in [0, 1]")
    ranked = sorted(
        (float(value), name, index)
        for name, vector in scores.items()
        for index, value in enumerate(vector)
    )
    count = math.floor(fraction * len(ranked))
    mask = {n: torch.ones_like(v, dtype=torch.float32) for n, v in scores.items()}
    for _, name, index in ranked[:count]:
        mask[name][index] = 0
    return mask


def fine_tune(
    model,
    population,
    device,
    *,
    epochs=3,
    lr=2e-5,
    batch_size=256,
    microbatch_size=16,
    seed=42,
    callback=None,
):
    """Keep the caller's hard mask active throughout independent fine-tuning."""
    if min(epochs, batch_size, microbatch_size) < 1:
        raise ValueError("Positive epochs and batch sizes required")
    trainable = [p for p in model.model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    training = model.model.training
    model.model.train()
    history = []
    try:
        for epoch in range(epochs):
            order = torch.randperm(len(population), generator=generator).tolist()
            for start in range(0, len(order), batch_size):
                started = time.perf_counter()
                rows = order[start : start + batch_size]
                optimizer.zero_grad(set_to_none=True)
                total = 0.0
                for pixels, labels, weight in _chunks(population, rows, microbatch_size, device):
                    loss = F.cross_entropy(model.image_logits(pixels, device).float(), labels)
                    (weight * loss).backward()
                    total += weight * float(loss.detach())
                if not math.isfinite(total) or any(
                    p.grad is not None and not torch.isfinite(p.grad).all() for p in trainable
                ):
                    raise FloatingPointError("Nonfinite fine-tuning loss or gradient")
                optimizer.step()
                row = {
                    "epoch": epoch,
                    "step": len(history),
                    "loss": total,
                    "batch_indices": rows,
                    "elapsed_seconds": time.perf_counter() - started,
                }
                history.append(row)
                if callback:
                    callback(row)
        return history
    finally:
        model.model.train(training)
