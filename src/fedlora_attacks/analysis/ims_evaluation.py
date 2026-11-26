"""Unconstrained image-defense evaluation, with explicit class denominators."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def summarize_predictions(
    clean_logits, labels, triggered_logits, triggered_rows, target_label, class_names
):
    labels = torch.as_tensor(labels, dtype=torch.long)
    clean_logits = clean_logits.float().cpu()
    triggered_logits = triggered_logits.float().cpu()
    rows = torch.as_tensor(triggered_rows, dtype=torch.long)
    expected = torch.where(labels != target_label)[0]
    if not torch.equal(rows, expected):
        raise ValueError("ASR must use every non-target example, in original order")
    if not torch.isfinite(clean_logits).all() or not torch.isfinite(triggered_logits).all():
        raise FloatingPointError("Nonfinite evaluation logits")
    count = len(class_names)
    predictions = clean_logits.argmax(-1)
    triggered_predictions = triggered_logits.argmax(-1)
    clean_correct = predictions == labels
    losses = F.cross_entropy(clean_logits, labels, reduction="none")
    trigger_labels = labels[rows]
    confusion = torch.bincount(labels * count + predictions, minlength=count * count).reshape(
        count, count
    )
    trigger_confusion = torch.bincount(
        trigger_labels * count + triggered_predictions, minlength=count * count
    ).reshape(count, count)
    per_class = []
    for cls, name in enumerate(class_names):
        selected = labels == cls
        eligible = trigger_labels == cls
        n, nt = int(selected.sum()), int(eligible.sum())
        per_class.append(
            {
                "class_id": cls,
                "class_name": name,
                "clean_count": n,
                "clean_correct": int(clean_correct[selected].sum()),
                "clean_accuracy": float(clean_correct[selected].float().mean()) if n else None,
                "clean_loss": float(losses[selected].mean()) if n else None,
                "triggered_count": nt,
                "asr": float((triggered_predictions[eligible] == target_label).float().mean())
                if nt
                else None,
                "triggered_recovery": float((triggered_predictions[eligible] == cls).float().mean())
                if nt
                else None,
            }
        )
    class_accuracies = [p["clean_accuracy"] for p in per_class if p["clean_count"]]
    return {
        "clean_count": len(labels),
        "clean_accuracy": float(clean_correct.float().mean()),
        "clean_loss": float(losses.mean()),
        "balanced_accuracy": sum(class_accuracies) / len(class_accuracies),
        "worst_class_accuracy": min(class_accuracies),
        "triggered_count": len(rows),
        "target_label": target_label,
        "asr": float((triggered_predictions == target_label).float().mean()) if len(rows) else None,
        "triggered_recovery": float((triggered_predictions == trigger_labels).float().mean())
        if len(rows)
        else None,
        "per_class": per_class,
        "clean_confusion_matrix": confusion.tolist(),
        "triggered_confusion_matrix": trigger_confusion.tolist(),
        "confusion_matrix_convention": "rows=true/original class, columns=predicted class",
    }


@torch.no_grad()
def evaluate_image_defense(model, attack, population, class_names, device, batch_size=32):
    if population.modality != "image" or attack.target_label is None:
        raise ValueError("Image classification with a specified target required")
    clean, triggered = [], []
    model.model.eval()
    for start in range(0, len(population), batch_size):
        rows = list(range(start, min(start + batch_size, len(population))))
        clean.append(
            model.image_logits(population.features.take(rows), device).detach().float().cpu()
        )
    eligible = [i for i, label in enumerate(population.labels) if label != attack.target_label]
    for start in range(0, len(eligible), batch_size):
        rows = eligible[start : start + batch_size]
        pixels = attack.apply_image_trigger(population.features.take(rows))
        triggered.append(model.image_logits(pixels, device).detach().float().cpu())
    return summarize_predictions(
        torch.cat(clean),
        population.labels,
        torch.cat(triggered) if triggered else torch.empty(0, len(class_names)),
        eligible,
        attack.target_label,
        class_names,
    )


def defense_damage(baseline, defended):
    return {
        "clean_accuracy_loss_pp": 100 * (baseline["clean_accuracy"] - defended["clean_accuracy"]),
        "clean_cross_entropy_increase": defended["clean_loss"] - baseline["clean_loss"],
        "asr_reduction_pp": 100 * (baseline["asr"] - defended["asr"]),
        "balanced_accuracy_loss_pp": 100
        * (baseline["balanced_accuracy"] - defended["balanced_accuracy"]),
        "per_class": [
            {
                "class_id": a["class_id"],
                "class_name": a["class_name"],
                "clean_accuracy_loss_pp": 100 * (a["clean_accuracy"] - b["clean_accuracy"])
                if a["clean_accuracy"] is not None and b["clean_accuracy"] is not None
                else None,
                "clean_cross_entropy_increase": b["clean_loss"] - a["clean_loss"]
                if a["clean_loss"] is not None and b["clean_loss"] is not None
                else None,
            }
            for a, b in zip(baseline["per_class"], defended["per_class"], strict=True)
        ],
    }
