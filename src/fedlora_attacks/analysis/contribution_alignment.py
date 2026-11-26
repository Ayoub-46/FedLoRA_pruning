"""Exact CLIP block-channel target-logit contributions for trigger alignment."""

from __future__ import annotations

import torch


def apply_patch(pixels: torch.Tensor, patch: torch.Tensor) -> torch.Tensor:
    """Replace the bottom-right patch in normalized CLIP pixel space."""
    if pixels.ndim != 4 or pixels.shape[1] != 3 or patch.ndim != 3 or patch.shape[0] != 3:
        raise ValueError("Expected pixels (B,3,H,W) and patch (3,P,P)")
    if patch.shape[1] != patch.shape[2] or patch.shape[1] > min(pixels.shape[-2:]):
        raise ValueError("Invalid patch size")
    p = patch.shape[1]
    result = pixels.clone()
    result[:, :, -p:, -p:] = patch.to(pixels)
    return result


def exact_contributions(model, masks, pixels, target: int, coordinates, device):
    """Return z_t(x)-z_t(x; block output channel zeroed), retaining gradients."""
    if not coordinates:
        raise ValueError("At least one channel is required")
    previous = masks.gates
    try:
        masks.set_zeros([])
        intact = model.image_logits(pixels, device).float()[:, target]
        values = []
        for name, channel in coordinates:
            if name not in masks.sizes or not 0 <= channel < masks.sizes[name]:
                raise ValueError(f"Invalid block channel: {name}, {channel}")
            gates = {n: torch.ones(k, device=device) for n, k in masks.sizes.items()}
            gates[name][channel] = 0
            masks.set_soft_gates(gates)
            ablated = model.image_logits(pixels, device).float()[:, target]
            values.append(intact - ablated)
        return torch.stack(values, dim=-1)
    finally:
        masks.gates = previous


def screened_channels(model, masks, pixels, target: int, per_layer: int, device):
    """Screen positive clean target-logit gate gradients within every CLIP block."""
    if per_layer < 1 or any(per_layer > size for size in masks.sizes.values()):
        raise ValueError("Invalid per-layer channel count")
    previous = masks.gates
    try:
        gates = {name: torch.ones(k, device=device, requires_grad=True)
                 for name, k in masks.sizes.items()}
        masks.set_soft_gates(gates)
        logit = model.image_logits(pixels, device).float()[:, target].mean()
        gradients = torch.autograd.grad(logit, list(gates.values()))
        selected = []
        for (name, _), gradient in zip(gates.items(), gradients, strict=True):
            ranked = []
            for channel, score in enumerate(gradient.detach().float().cpu().tolist()):
                if score > 0:
                    ranked.append((score, channel))
            if len(ranked) < per_layer:
                raise ValueError(f"Too few positive clean target channels in {name}")
            ranked.sort(key=lambda row: (-row[0], row[1]))
            selected.extend((name, channel) for _, channel in ranked[:per_layer])
        return selected
    finally:
        masks.gates = previous


def mmd2(first: torch.Tensor, reference: torch.Tensor, bandwidth: torch.Tensor):
    """Biased Gaussian MMD on whole contribution vectors; valid for singleton batches."""
    if first.ndim != 2 or reference.ndim != 2 or first.shape[1] != reference.shape[1]:
        raise ValueError("Contribution populations need equal channel dimensions")
    if first.shape[0] == 0 or reference.shape[0] == 0 or bandwidth.item() <= 0:
        raise ValueError("Empty population or invalid bandwidth")
    scale = bandwidth.detach().to(first).clamp_min(1e-8)
    a = torch.pdist(first, p=2).square()
    b = torch.pdist(reference, p=2).square()
    cross = torch.cdist(first, reference).square()
    n, m = first.shape[0], reference.shape[0]
    result = first.new_zeros(())
    for factor in (0.5, 1.0, 2.0):
        h = scale * factor
        aa = (2 * torch.exp(-a / h).sum() + n) / (n * n)
        bb = (2 * torch.exp(-b / h).sum() + m) / (m * m)
        ab = torch.exp(-cross / h).mean()
        result = result + aa + bb - 2 * ab
    return result / 3
