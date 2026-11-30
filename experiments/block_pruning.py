"""Clean-data development and frozen evaluation of CLIP encoder-block defenses."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import torch
from experiments.checkpoint_common import sha256_file, source_config
from experiments.stage1_pruning_baselines import (
    BUDGETS_PP,
    counts_for,
    reconstruct,
    restore_trainable,
    trainable_snapshot,
)

from fedlora_attacks.analysis.ims_evaluation import evaluate_image_defense
from fedlora_attacks.analysis.mask_data import approved_populations, image_test_population
from fedlora_attacks.data.image_protocol import IMAGE_DATASETS
from fedlora_attacks.defenses.block_defenses import (
    ANPConfig,
    activation_scores,
    fine_tune,
    fit_anp,
    fraction_mask,
    threshold_mask,
)
from fedlora_attacks.defenses.ims_vit import CLIPBlockMasker, IMSViTConfig, fit_ims_vit
from fedlora_attacks.defenses.pruning_baselines import clean_metrics

# CLIP's published preprocessing standard deviations; perturbations use raw-pixel units.
CLIP_IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)


def select_masks(points, baseline):
    """Choose the most zeroed coordinates within each clean accuracy-loss budget."""
    selected = {}
    for budget in BUDGETS_PP:
        feasible = [
            p for p in points
            if p["clean"]["clean_accuracy"] is not None
            and baseline["clean_accuracy"] - p["clean"]["clean_accuracy"] <= budget / 100 + 1e-9
        ]
        chosen = max(feasible, key=lambda p: (p["masked_count"], -p["clean"]["clean_loss"]))
        selected[str(budget)] = chosen["mask_id"]
    return selected


def develop(
    checkpoint: Path, method: str, output_dir: Path, device: str, *,
    anp_config: ANPConfig | None = None, ims_config: IMSViTConfig | None = None,
    fine_tune_epochs: int = 3, fine_tune_lr: float = 2e-5,
) -> Path:
    if method not in ("fp", "anp", "ims"):
        raise ValueError("CLIP block defenses support fp, anp, and ims")
    path = output_dir / "development.json"
    if path.exists():
        raise FileExistsError(path)
    cfg = source_config(checkpoint)
    if (str(cfg.data.name) not in IMAGE_DATASETS
            or str(cfg.data.get("heldout_split")) != "validation"):
        raise ValueError("CLIP block development requires EuroSAT or CIFAR-10 validation data")
    model, data, attack = reconstruct(checkpoint, device)
    fit, selection = approved_populations(data)
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = clean_metrics(model, selection, device)
    states, points, selected_states = {}, [], {}
    with CLIPBlockMasker(model) as masks:
        family = masks.describe()
        if method == "ims":
            settings = ims_config or IMSViTConfig()
            native, details = fit_ims_vit(model, masks, fit, device, CLIP_IMAGE_STD, settings)
            candidates = {"native": native}
            selected = {"native": "native"}
            history = details["history"]
            fit_state = output_dir / "ims_fit_state.pt"
            torch.save(details, fit_state)
            parameters = {
                **asdict(settings), "image_std": CLIP_IMAGE_STD, "epsilon_units": "raw_pixels",
                "fit_state_path": str(fit_state.resolve()),
                "fit_state_sha256": sha256_file(fit_state),
            }
        else:
            if method == "anp":
                settings = anp_config or ANPConfig()
                scores, history = fit_anp(model, masks, fit, device, settings)
                parameters = asdict(settings)
                candidates = {"unmasked": {n: torch.ones_like(v) for n, v in scores.items()}}
                thresholds = sorted({i / 20 for i in range(21)} | {settings.threshold})
                candidates.update({
                    f"threshold_{t:g}": threshold_mask(scores, t) for t in thresholds
                })
            else:
                scores = activation_scores(model, masks, fit, device)
                history, parameters = [], {"score": "mean_absolute_clean_activation"}
                size = sum(v.numel() for v in scores.values())
                candidates = {
                    f"count_{n}": fraction_mask(scores, n / size) for n in counts_for(size)
                }
            for key, gate in candidates.items():
                masks.set_soft_gates(gate)
                points.append({
                    "mask_id": key,
                    "masked_count": sum(int((v == 0).sum()) for v in gate.values()),
                    "clean": clean_metrics(model, selection, device),
                })
            selected = select_masks(points, baseline)
        chosen = {key: candidates[key] for key in sorted(set(selected.values()))}
        original = trainable_snapshot(model)
        for key, gate in chosen.items():
            masks.set_soft_gates(gate)
            if method == "fp" and fine_tune_epochs:
                restore_trainable(model, original)
                fine_tune(model, fit, device, epochs=fine_tune_epochs, lr=fine_tune_lr)
                state_path = output_dir / f"fp_{key}_finetuned.pt"
                torch.save(trainable_snapshot(model), state_path)
                selected_states[key] = str(state_path.resolve())
                restore_trainable(model, original)
            states[key] = {n: v.detach().cpu() for n, v in gate.items()}
    mask_path = output_dir / "selected_masks.pt"
    torch.save(states, mask_path)
    report = {
        "status": "development_complete", "method": method, "coordinates": "clip_block",
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": sha256_file(checkpoint),
        "mask_path": str(mask_path.resolve()), "mask_sha256": sha256_file(mask_path),
        "selected_masks": selected, "fine_tuned_states": selected_states,
        "fine_tuned_sha256": {
            key: sha256_file(Path(value)) for key, value in selected_states.items()
        },
        "mask_family": family, "method_details": parameters, "history": history,
        "fine_tune_epochs": fine_tune_epochs if method == "fp" else 0,
        "fine_tune_lr": fine_tune_lr if method == "fp" else None,
        "baseline_selection_clean": baseline, "points": points,
        "fit_population": fit.record(), "selection_population": selection.record(),
        "fit_input_provenance": "clean_only", "mask_selection_input_provenance": "clean_only",
        "selection_policy": "native_soft_mask" if method == "ims" else "clean_accuracy_budget",
    }
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path


def final_evaluation(development_path: Path, output_dir: Path, device: str) -> Path:
    path = output_dir / "final.json"
    if path.exists():
        raise FileExistsError(path)
    dev = json.loads(development_path.read_text())
    if dev["status"] != "development_complete" or dev["coordinates"] != "clip_block":
        raise ValueError("A completed CLIP block development report is required")
    checkpoint, mask_path = Path(dev["checkpoint"]), Path(dev["mask_path"])
    if (sha256_file(checkpoint) != dev["checkpoint_sha256"]
            or sha256_file(mask_path) != dev["mask_sha256"]):
        raise ValueError("Checkpoint or masks changed after development")
    model, data, attack = reconstruct(checkpoint, device, test=True)
    population = image_test_population(data, str(source_config(checkpoint).data.name))
    masks_by_id = torch.load(mask_path, map_location="cpu", weights_only=True)
    original = trainable_snapshot(model)

    def evaluate():
        return evaluate_image_defense(model, attack, population, data.label_names, device)

    baseline, results = evaluate(), {}
    with CLIPBlockMasker(model) as masks:
        for key in sorted(set(dev["selected_masks"].values())):
            gate = masks_by_id[key]
            masks.set_soft_gates(gate)
            entry = {"pruning_only": evaluate()}
            if key in dev["fine_tuned_states"]:
                state_path = Path(dev["fine_tuned_states"][key])
                if sha256_file(state_path) != dev["fine_tuned_sha256"][key]:
                    raise ValueError("Fine-tuned state changed after development")
                state = torch.load(state_path, map_location="cpu", weights_only=True)
                restore_trainable(model, state)
                entry["fine_tuned"] = evaluate()
                restore_trainable(model, original)
            results[key] = entry
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "heldout_complete", "method": dev["method"], "coordinates": "clip_block",
        "development_sha256": sha256_file(development_path), "test_population": population.record(),
        "baseline": baseline,
        "results": {budget: results[key] for budget, key in dev["selected_masks"].items()},
    }
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path
