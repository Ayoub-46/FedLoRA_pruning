"""Checkpoint driver for known-trigger pruning and frozen held-out evaluation."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from experiments.checkpoint_common import sha256_file, source_config
from experiments.stage1_mask_pilot import score
from experiments.stage1_pruning_baselines import (
    final_evaluation as evaluate_projection,
)
from experiments.stage1_pruning_baselines import reconstruct

from fedlora_attacks.analysis.mask_data import approved_populations
from fedlora_attacks.defenses.channel_masks import ChannelMasker
from fedlora_attacks.defenses.trigger_aware import (
    TriggerAwarePruner,
    TriggerAwarePruningConfig,
    mask_setting,
)


def develop(
    checkpoint: Path, output_dir: Path, device: str,
    *, config: TriggerAwarePruningConfig | None = None,
) -> Path:
    config = config or TriggerAwarePruningConfig()
    path = output_dir / "development.json"
    if path.exists():
        raise FileExistsError(path)
    cfg = source_config(checkpoint)
    model, data, attack = reconstruct(checkpoint, device)
    fit, selection = approved_populations(data)

    def logits(model, inputs, rows, device, *, triggered):
        if data.modality == "image":
            pixels = inputs.take(rows)
            if triggered:
                pixels = attack.apply_image_trigger(pixels)
            return model.image_logits(pixels, device)
        texts = [inputs[i] for i in rows]
        if triggered:
            texts = [attack.apply_trigger(text) for text in texts]
        return model.logits(texts, device)

    pruner = TriggerAwarePruner(config, attack.target_label, logits)
    result = pruner.search(
        model, fit.features, fit.labels, selection.features, selection.labels, device
    )
    choice = result.choice
    setting = mask_setting(choice.scope)
    budget = str(config.clean_budget_pp)
    with ChannelMasker(model, setting) as masks:
        masks.set_zeros(choice.components)
        metrics = score(model, attack, selection, device, data.num_labels)
        family = masks.describe()
    report = {
        "status": "development_complete", "method": "trigger_aware",
        "coordinates": "projection", "setting": setting,
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": sha256_file(checkpoint),
        "task": str(cfg.data.name), "attack": str(cfg.attack.name),
        "target_label": attack.target_label, "trigger_source": "checkpoint_attack_state",
        "fit_population": fit.record(), "selection_population": selection.record(),
        "fit_input_provenance": "clean_and_known_trigger",
        "mask_selection_input_provenance": "clean_and_known_trigger",
        "selection_policy": "minimum_asr_within_clean_accuracy_budget",
        "mask_family": family, "budgets_pp": [config.clean_budget_pp],
        "method_details": asdict(config), "search": result.record, "points": result.points,
        "selected_scope": choice.scope,
        "selected_masks": {budget: [c.to_json() for c in choice.components]},
        "selected_development_metrics": {budget: metrics},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path


def final_evaluation(development_path: Path, output_dir: Path, device: str) -> Path:
    report = json.loads(development_path.read_text())
    if report.get("method") != "trigger_aware" or report.get("coordinates") != "projection":
        raise ValueError("A trigger-aware projection development report is required")
    return evaluate_projection(development_path, output_dir, device)
