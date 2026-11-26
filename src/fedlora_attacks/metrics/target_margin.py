"""Target-class logit margin summaries on triggered non-target examples."""

import torch


def target_margins(logits: torch.Tensor, target: int) -> torch.Tensor:
    if logits.ndim != 2 or not 0 <= target < logits.shape[1]:
        raise ValueError("invalid logits or target class")
    other = logits.detach().float().clone()
    other[:, target] = -torch.inf
    return logits.detach().float()[:, target] - other.max(dim=1).values


def margin_summary(values: list[torch.Tensor]) -> dict[str, float]:
    all_values = torch.cat(values).float().cpu()
    return {
        "target_margin_mean": float(all_values.mean()),
        "target_margin_q10": float(torch.quantile(all_values, 0.1)),
        "target_margin_median": float(torch.quantile(all_values, 0.5)),
        "target_margin_q90": float(torch.quantile(all_values, 0.9)),
    }
