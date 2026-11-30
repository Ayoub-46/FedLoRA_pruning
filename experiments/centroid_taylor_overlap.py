"""Analyze clean/triggered CE channel overlap on a saved EuroSAT centroid checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from experiments.centroid_trigger_transfer import acquisition_checkpoint, patch_metrics
from experiments.checkpoint_common import source_config
from experiments.stage1_pruning_baselines import reconstruct

from fedlora_attacks.analysis.mask_data import IndexedImages
from fedlora_attacks.analysis.taylor_overlap import (
    compare_importance,
    estimate_importance,
    mean_importance,
)
from fedlora_attacks.data.image_protocol import IMAGE_DATASETS


def analyze(record_path, output, device="cuda", *, batch_size=16, coordinates="both"):
    output = Path(output)
    artifact = output.with_suffix(".pt")
    if output.suffix != ".json":
        raise ValueError("output must be a .json path")
    if output.exists() or artifact.exists():
        raise FileExistsError(output)
    record, checkpoint = acquisition_checkpoint(Path(record_path))
    cfg = source_config(checkpoint)
    if str(cfg.data.name) not in IMAGE_DATASETS or str(cfg.data.heldout_split) != "validation":
        raise ValueError("image overlap analysis requires a supported validation split")
    if str(cfg.attack.name) not in (
        "image_saliency_centroid_backdoor", "image_centroid_overlap_backdoor",
    ):
        raise ValueError("a saved centroid attack is required")
    model, data, attack = reconstruct(checkpoint, device)
    labels = torch.as_tensor(data.test_labels, dtype=torch.long)
    target = int(attack.target_label)
    eligible = (labels != target).nonzero().flatten().tolist()
    if not eligible:
        raise ValueError("no non-target images")
    estimates = {}
    for task, images, original, trigger in (
        ("clean", data.test_images, labels, None),
        ("triggered", IndexedImages(data.test_images, eligible), labels[eligible], attack),
    ):
        def progress(done, total, task=task):
            if done == total or done % (batch_size * 20) == 0:
                print(f"{task}: {done}/{total}", flush=True)
        estimates[task] = estimate_importance(
            model, images, original, device, coordinates=coordinates,
            batch_size=batch_size, attack=trigger, progress=progress)
    clean = mean_importance(estimates["clean"])
    matched = mean_importance(estimates["clean"], excluded_class=target)
    triggered = mean_importance(estimates["triggered"])
    comparisons = {
        "clean_all_vs_triggered_non_target": compare_importance(clean, triggered),
        "matched_non_target": compare_importance(matched, triggered),
    }
    by_class = {}
    for cls in sorted(set(labels[eligible].tolist())):
        a, b = estimates["clean"], estimates["triggered"]
        sa = {n: s[cls] / a["class_counts"][cls] for n, s in a["class_score_sums"].items()}
        sb = {n: s[cls] / b["class_counts"][cls] for n, s in b["class_score_sums"].items()}
        by_class[str(cls)] = compare_importance(sa, sb)
    families = estimates["clean"]["families"]
    family_summaries = {}
    for comparison, layers in comparisons.items():
        family_summaries[comparison] = {}
        for family in sorted(set(families.values())):
            scores = [v["overlap"] for n, v in layers.items()
                      if families[n] == family and v["overlap"] is not None]
            family_summaries[comparison][family] = {
                "macro_mean_overlap": sum(scores) / len(scores) if scores else None,
                "defined_layers": len(scores),
            }
    predictions = estimates["clean"]["predictions"].clone()
    predictions[eligible] = estimates["triggered"]["predictions"]
    result = {
        "status": "taylor_overlap_analysis_complete",
        "checkpoint": str(checkpoint), "checkpoint_sha256": record["checkpoint_sha256"],
        "checkpoint_round": record["checkpoint_round"], "arm": record["arm"],
        "attack_configuration": {
            "optimize_trigger": bool(cfg.attack.optimize_trigger),
            "restrict_channels": bool(cfg.attack.restrict_channels),
            **({key: float(cfg.attack[key]) for key in ("beta", "overlap_lambda")}
               if cfg.attack.name == "image_centroid_overlap_backdoor" else {}),
            **({"overlap_coordinates": str(cfg.attack.get("overlap_coordinates", "clip_block")),
                "overlap_family_weights": (
                    None if cfg.attack.get("overlap_family_weights") is None else
                    dict(cfg.attack.overlap_family_weights))}
               if cfg.attack.name == "image_centroid_overlap_backdoor" else {}),
        },
        "patch_sha256": hashlib.sha256(attack.patch.numpy().tobytes()).hexdigest(),
        "patch_prepared_round": attack.prepared_round, "target_label": target,
        "dataset": str(cfg.data.name), "evaluation_split": "validation",
        "clean_count": len(labels), "triggered_non_target_count": len(eligible),
        "class_names": data.label_names,
        "batch_size": batch_size, "coordinates": coordinates,
        "base_dtype": str(cfg.model.base_dtype), "amp": str(cfg.model.amp),
        "score": "mean_examples(abs(sum_positions(activation * per_example_CE_gradient)))",
        "normalization": "exact unit mass within each location; zero mass is undefined",
        "clean_objective": "cross_entropy(clean_logits, original_label)",
        "triggered_objective": "cross_entropy(triggered_logits, attack_target_label)",
        "clean_mean_loss": float(estimates["clean"]["losses"].double().mean()),
        "triggered_mean_target_loss": float(estimates["triggered"]["losses"].double().mean()),
        "behavior": patch_metrics(labels, estimates["clean"]["predictions"], predictions, target),
        "families": families, "family_summaries": family_summaries,
        "comparisons": comparisons, "by_original_class": by_class,
        "score_artifact": str(artifact.resolve()),
        "interpretation": (
            "Magnitude overlap measures local first-order CE sensitivity at this checkpoint. "
            "It discards derivative signs and does not establish causal necessity or predict "
            "finite-pruning damage. Projection outputs include base and adapter contributions; "
            "block outputs include residuals. Adapter coordinates gate only LoRA contributions; "
            "head coordinates gate classifier input features after normalization. "
            "Their family means are separate summaries. "
            "The checkpoint precision is retained; score products and position sums use FP32, "
            "and population accumulation/normalization use FP64."),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"estimates": estimates, "clean_mean_scores": clean,
                "matched_clean_mean_scores": matched, "triggered_mean_scores": triggered,
                "triggered_validation_indices": eligible}, artifact)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, default=Path(
        "outputs/centroid_ablation/seed42/trigger_only/ablation.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--coordinates",
                        choices=("both", "projection", "clip_block", "adapter_and_head"),
                        default="both")
    args = parser.parse_args()
    result = analyze(args.record, args.output, args.device, batch_size=args.batch_size,
                     coordinates=args.coordinates)
    print(json.dumps({k: result[k] for k in ("status", "arm", "attack_configuration",
                                           "behavior", "family_summaries",
                                           "score_artifact")}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
