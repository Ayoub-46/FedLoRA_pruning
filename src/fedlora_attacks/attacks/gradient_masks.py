"""Global scalar-coordinate masks selected by absolute clean-loss gradients."""

from __future__ import annotations

import math

import torch


def topk_clean_gradient_mask(parameters, clean_gradients, percent: float):
    """Select exactly ceil(percent * N / 100) coordinates across all parameters.

    Unused clean gradients have score zero. Ties at the cutoff are resolved by
    parameter-list order, then flattened coordinate order. No loss gradient is
    modified or rescaled by this function.
    """
    if isinstance(percent, bool) or not math.isfinite(percent) or not 0 < percent <= 100:
        raise ValueError("gradient_topk_percent must be finite and in (0, 100]")
    if not parameters:
        raise ValueError("gradient selection requires trainable parameters")
    if len(parameters) != len(clean_gradients):
        raise ValueError("parameters and clean gradients must have equal lengths")
    device = parameters[0].device
    values = []
    for parameter, gradient in zip(parameters, clean_gradients, strict=True):
        if not parameter.requires_grad or parameter.device != device:
            raise ValueError("gradient selection requires trainable parameters on one device")
        if gradient is None:
            values.append(torch.zeros(parameter.numel(), device=device, dtype=torch.float32))
        else:
            if gradient.shape != parameter.shape or gradient.is_sparse:
                raise ValueError("clean gradients must be dense and match their parameters")
            values.append(gradient.detach().float().abs().reshape(-1))
    scores = torch.cat(values)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("nonfinite clean gradient in top-k selection")
    count = min(scores.numel(), math.ceil(percent * scores.numel() / 100))
    if count == scores.numel():
        selected = torch.ones_like(scores, dtype=torch.bool)
        threshold = scores.min()
    else:
        threshold = torch.topk(scores, count, sorted=False).values.min()
        selected = scores > threshold
        remaining = count - int(selected.sum())
        ties = torch.nonzero(scores == threshold, as_tuple=False).flatten()
        selected[ties[:remaining]] = True
    projection, offset = {}, 0
    for parameter in parameters:
        end = offset + parameter.numel()
        projection[id(parameter)] = selected[offset:end].reshape(parameter.shape)
        offset = end
    return projection, {
        "selection_unit": "scalar_parameter",
        "gradient_topk_percent": float(percent),
        "selected_parameter_count": count,
        "trainable_parameter_count": scores.numel(),
        "selected_parameter_fraction": count / scores.numel(),
        "last_threshold_abs_clean_gradient": float(threshold),
    }
