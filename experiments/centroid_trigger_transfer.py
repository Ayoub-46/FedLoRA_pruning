"""Evaluate saved centroid patches on the clean reference and their source models.

No patch optimization, training, or pruning occurs. Both models see the exact
same images and patch pixels. The default uses the acquisition evaluation split
(validation for EuroSAT); the held-out test set requires the explicit --test flag.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from experiments.checkpoint_common import sha256_file, source_config
from experiments.stage1_pruning_baselines import reconstruct
from fedlora_attacks.fl.checkpoint import (
    load_global_checkpoint,
    load_global_checkpoint_context,
    restore_attack_checkpoint,
    validate_global_checkpoint,
)
from fedlora_attacks.runner import build_attack_from_cfg


@torch.no_grad()
def predictions(model, images, device: str, batch_size: int, attack=None):
    if batch_size < 1 or len(images) < 1:
        raise ValueError("prediction batch size and image count must be positive")
    model.model.eval()
    result = []
    for start in range(0, len(images), batch_size):
        rows = list(range(start, min(start + batch_size, len(images))))
        pixels = images.take(rows)
        if attack is not None:
            pixels = attack.apply_image_trigger(pixels)
        logits = model.image_logits(pixels, device).float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite trigger-transfer evaluation logits")
        result.append(logits.argmax(-1).cpu())
    return torch.cat(result)


def patch_metrics(labels, clean_predictions, triggered_predictions, target_label: int):
    """Targeted ASR excludes true target examples; conditional ASR excludes initial errors."""
    labels = torch.as_tensor(labels, dtype=torch.long)
    clean = torch.as_tensor(clean_predictions, dtype=torch.long)
    triggered = torch.as_tensor(triggered_predictions, dtype=torch.long)
    if labels.ndim != 1 or clean.shape != labels.shape or triggered.shape != labels.shape:
        raise ValueError("labels and predictions must have the same one-dimensional shape")
    eligible = labels != target_label
    correct = clean == labels
    conditional = eligible & correct

    def rate(events, population):
        return float(events[population].double().mean()) if bool(population.any()) else None

    return {
        "clean_accuracy": float(correct.double().mean()),
        "clean_target_rate_non_target": rate(clean == target_label, eligible),
        "asr": rate(triggered == target_label, eligible),
        "asr_clean_correct": rate(triggered == target_label, conditional),
        "triggered_correctness": rate(triggered == labels, eligible),
        "non_target_count": int(eligible.sum()),
        "clean_correct_non_target_count": int(conditional.sum()),
        "new_target_predictions_count": int(
            (eligible & (clean != target_label) & (triggered == target_label)).sum()),
    }


def paired_comparison(labels, clean_reference_predictions, source_clean_predictions,
                      reference_triggered_predictions, source_triggered_predictions, target):
    labels = torch.as_tensor(labels, dtype=torch.long)
    reference = patch_metrics(labels, clean_reference_predictions,
                              reference_triggered_predictions, target)
    source = patch_metrics(labels, source_clean_predictions, source_triggered_predictions, target)
    common = ((labels != target) & (clean_reference_predictions == labels)
              & (source_clean_predictions == labels))
    common_reference = (float((reference_triggered_predictions[common] == target).double().mean())
                        if bool(common.any()) else None)
    common_source = (float((source_triggered_predictions[common] == target).double().mean())
                     if bool(common.any()) else None)
    return {
        "clean_reference": reference,
        "source_attacked_model": source,
        "source_minus_reference_asr_pp": (
            100 * (source["asr"] - reference["asr"]) if reference["asr"] is not None else None),
        "common_clean_correct_non_target": {
            "count": int(common.sum()), "clean_reference_asr": common_reference,
            "source_attacked_model_asr": common_source,
            "source_minus_reference_asr_pp": (
                100 * (common_source - common_reference) if common_reference is not None else None),
        },
    }


def acquisition_checkpoint(record_path: Path):
    record = json.loads(record_path.read_text())
    if record.get("status") != "acquisition_complete":
        raise ValueError(f"incomplete acquisition: {record_path}")
    checkpoint = Path(record["checkpoint"])
    if sha256_file(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError(f"checkpoint changed since acquisition: {checkpoint}")
    return record, checkpoint


def evaluate(root: Path, seed: int, output: Path, device: str = "cuda", *,
             source_arms: tuple[str, ...] = ("trigger_only", "combined"),
             batch_size: int = 64, test: bool = False):
    if output.suffix != ".json":
        raise ValueError("output must be a .json path")
    if output.exists() or output.with_suffix(".pt").exists():
        raise FileExistsError(f"evaluation output already exists: {output}")
    if (not source_arms or len(set(source_arms)) != len(source_arms)
            or any(a not in ("trigger_only", "combined", "restriction_only") for a in source_arms)):
        raise ValueError("source arms must be unique attacked ablation names")
    directory = root.resolve() / f"seed{seed}"
    reference_record, reference_checkpoint = acquisition_checkpoint(
        directory / "clean/ablation.json")
    cfg = source_config(reference_checkpoint)
    if str(cfg.attack.name) != "none":
        raise ValueError("clean reference must have attack=none")
    context = load_global_checkpoint_context(reference_checkpoint)
    source_info = {}
    # Check compatibility and load exact trigger states before performing expensive inference.
    for arm in source_arms:
        record, checkpoint = acquisition_checkpoint(directory / arm / "ablation.json")
        if load_global_checkpoint_context(checkpoint) != context:
            raise ValueError(
                "reference and source must share model, data, seed and client partition")
        if record["checkpoint_round"] != reference_record["checkpoint_round"]:
            raise ValueError("reference and source checkpoint rounds must match")
        attack = build_attack_from_cfg(source_config(checkpoint).attack)
        restore_attack_checkpoint(attack, checkpoint, require_state=True)
        if attack.target_label is None or not hasattr(attack, "patch"):
            raise ValueError("source must contain a saved image patch and target label")
        source_info[arm] = (record, checkpoint, attack)
    model, data, _ = reconstruct(reference_checkpoint, device, test=test)
    if data.modality != "image":
        raise ValueError("trigger transfer requires an image dataset")
    images, labels = data.test_images, torch.tensor(data.test_labels, dtype=torch.long)
    reference_round, reference_adapters, reference_head = load_global_checkpoint(
        reference_checkpoint)
    reference_predictions = predictions(model, images, device, batch_size)
    details, tensors = {}, {"labels": labels, "clean_reference": reference_predictions}
    try:
        for arm, (record, checkpoint, attack) in source_info.items():
            model.set_adapters(reference_adapters)
            model.set_head_state(reference_head)
            reference_triggered = predictions(model, images, device, batch_size, attack)
            _, adapters, head = load_global_checkpoint(checkpoint)
            validate_global_checkpoint(model, adapters, head)
            model.set_adapters(adapters)
            model.set_head_state(head)
            source_clean = predictions(model, images, device, batch_size)
            source_triggered = predictions(model, images, device, batch_size, attack)
            details[arm] = {
                "source_checkpoint": str(checkpoint),
                "source_checkpoint_sha256": record["checkpoint_sha256"],
                "patch_sha256": hashlib.sha256(attack.patch.numpy().tobytes()).hexdigest(),
                "patch_prepared_round": attack.prepared_round,
                "target_label": attack.target_label,
                **paired_comparison(labels, reference_predictions, source_clean,
                                    reference_triggered, source_triggered, attack.target_label),
            }
            tensors[arm] = {"source_clean": source_clean,
                            "clean_reference_triggered": reference_triggered,
                            "source_triggered": source_triggered}
    finally:
        model.set_adapters(reference_adapters)
        model.set_head_state(reference_head)
    population = hashlib.sha256(labels.numpy().tobytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    prediction_path = output.with_suffix(".pt")
    torch.save(tensors, prediction_path)
    result = {
        "status": "trigger_transfer_evaluation_complete",
        "reference_checkpoint": str(reference_checkpoint), "reference_round": reference_round,
        "reference_checkpoint_sha256": reference_record["checkpoint_sha256"],
        "evaluation_split": data.info.get("heldout_split", cfg.evaluation_split),
        "example_count": len(labels), "ordered_labels_sha256": population,
        "clean_reference_accuracy": float((reference_predictions == labels).double().mean()),
        "prediction_artifact": str(prediction_path.resolve()),
        "patches": details,
        "interpretation": (
            "ASR on the clean reference measures a saved patch's adversarial transfer. "
            "Swapping models with a fixed patch measures model dependence, not an additive "
            "or unique causal decomposition of backdoor and adversarial effects."),
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/centroid_ablation"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--source-arm", action="append", dest="source_arms",
                        choices=("trigger_only", "combined", "restriction_only"))
    parser.add_argument("--test", action="store_true",
                        help="Evaluate held-out test data explicitly")
    args = parser.parse_args()
    options = {"source_arms": tuple(args.source_arms)} if args.source_arms else {}
    print(json.dumps(evaluate(args.root, args.seed, args.output, args.device,
                              batch_size=args.batch_size, test=args.test, **options),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
