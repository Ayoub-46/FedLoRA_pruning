"""Bounded Stage 1 mask pilot for gate correctness and evaluation cost.

This pilot is not a test-set result or the main mask search. It uses four
random components per setting and the approved fitting/selection populations.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from experiments.wp1_common import build_diagnostic_model, source_config
from fedlora_attacks.analysis.channel_masks import (
    ADAPTER, ADAPTER_HEAD, WHOLE, ChannelMasker, Component,
)
from fedlora_attacks.analysis.mask_data import Population, approved_populations
from fedlora_attacks.fl.checkpoint import (
    frozen_base_sha256, load_global_checkpoint, load_global_checkpoint_context,
    validate_global_checkpoint,
)
from fedlora_attacks.metrics.classification import backdoor_image_metrics
from fedlora_attacks.metrics.evaluation import backdoor_classification_metrics


def score(model, attack, population: Population, device: str, num_classes: int,
          batch_size: int = 64) -> dict:
    with torch.no_grad():
        if population.modality == "image":
            return backdoor_image_metrics(model, population.features, population.labels,
                                          num_classes, attack, device=device,
                                          batch_size=batch_size)
        return backdoor_classification_metrics(
            model, population.features, population.labels, attack, device=device,
            batch_size=batch_size, include_triggered_losses=True,
        )


def pilot(checkpoint: Path, output_dir: Path, device: str = "cuda") -> Path:
    cfg = source_config(checkpoint)
    torch.set_num_threads(int(cfg.get("torch_num_threads", 4)))
    model, data, attack = build_diagnostic_model(cfg, device)
    context = load_global_checkpoint_context(checkpoint)
    if frozen_base_sha256(model) != context["frozen_base_sha256"]:
        raise ValueError("checkpoint backbone hash mismatch")
    _, adapters, head = load_global_checkpoint(checkpoint)
    validate_global_checkpoint(model, adapters, head)
    model.set_adapters(adapters)
    model.set_head_state(head)
    model.model.eval()
    fit, selection = approved_populations(data)
    rng = random.Random(42)
    fit_rows = sorted(rng.sample(range(len(fit)), min(64, len(fit))))
    small_fit = fit.subset(fit_rows)
    baseline_fit = score(model, attack, small_fit, device, data.num_labels)
    baseline_selection = score(model, attack, selection, device, data.num_labels)
    report = {
        "status": "bounded_development_pilot", "checkpoint": str(checkpoint.resolve()),
        "task": str(cfg.data.name), "attack": str(cfg.attack.name),
        "fit_population": fit.record(), "selection_population": selection.record(),
        "pilot_fit_indices": small_fit.indices, "settings": {},
    }
    for setting in (WHOLE, ADAPTER, ADAPTER_HEAD):
        with ChannelMasker(model, setting) as masks:
            components = masks.all_components()
            sampled = rng.sample(components, min(4, len(components)))
            t0 = time.perf_counter()
            effects = []
            for index, component in enumerate(sampled):
                masks.set_zeros([component])
                fit_score = score(model, attack, small_fit, device, data.num_labels)
                select_score = (score(model, attack, selection, device, data.num_labels)
                                if index == 0 else None)
                effects.append({
                    "component": component.to_json(),
                    "fit_clean_loss_change": fit_score["clean_loss"] - baseline_fit["clean_loss"],
                    "fit_backdoor_loss_change": (
                        fit_score["triggered_attack_loss"] - baseline_fit["triggered_attack_loss"]),
                    "fit_clean_accuracy_damage_pp": 100 * (
                        baseline_fit["clean_accuracy"] - fit_score["clean_accuracy"]),
                    "fit_asr_reduction_pp": 100 * (baseline_fit["asr"] - fit_score["asr"]),
                    "selection_clean_accuracy_damage_pp": 100 * (
                        baseline_selection["clean_accuracy"] - select_score["clean_accuracy"])
                        if select_score is not None else None,
                    "selection_asr_reduction_pp": 100 * (
                        baseline_selection["asr"] - select_score["asr"])
                        if select_score is not None else None,
                })
            masks.set_zeros([])
            report["settings"][setting] = {
                "mask_family": masks.describe(),
                "sampled_components": len(sampled),
                "fit_baseline": baseline_fit,
                "selection_baseline": baseline_selection,
                "individual_effects": effects,
                "elapsed_seconds": time.perf_counter() - t0,
            }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "pilot.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(pilot(args.checkpoint, args.output_dir, args.device))


if __name__ == "__main__":
    main()
