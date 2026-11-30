"""Acquire EuroSAT or CIFAR-10 centroid-trigger / Taylor-overlap training variants."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from fedlora_attacks.config_compose import compose_config
from fedlora_attacks.data.image_protocol import IMAGE_DATASETS

VARIANTS = {
    "block": ("eurosat_centroid_overlap", "clip_block", "outputs/centroid_overlap"),
    "adapter_head": ("eurosat_centroid_overlap_adapter_head", "adapter_and_head",
                     "outputs/centroid_overlap_adapter_head"),
}


def train(seed, output_root, device, overrides, *, variant="block", dataset="eurosat",
          dry_run=False):
    if variant not in VARIANTS:
        raise ValueError("variant must be block or adapter_head")
    experiment, coordinates, default_root = VARIANTS[variant]
    if dataset not in IMAGE_DATASETS:
        raise ValueError("dataset must be eurosat or cifar10")
    if dataset != "eurosat":
        experiment = experiment.replace("eurosat_", f"{dataset}_", 1)
        default_root = default_root.replace("outputs/", f"outputs/{dataset}_", 1)
    output_root = default_root if output_root is None else output_root
    root = Path(output_root).resolve() / f"seed{seed}"
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    cfg = compose_config([
        f"experiment={experiment}", *overrides,
        f"seed={seed}", f"device={device}", f"output_dir={root}",
    ])
    if cfg.attack.name != "image_centroid_overlap_backdoor":
        raise ValueError("this driver requires the centroid overlap attack")
    if cfg.data.name != dataset:
        raise ValueError("Use --dataset to select the image benchmark and output root")
    if cfg.attack.overlap_coordinates != coordinates:
        raise ValueError("Use --variant to select overlap coordinates and its output root")
    if cfg.data.heldout_split != "validation" or cfg.evaluation_split != "validation":
        raise ValueError("overlap acquisition must evaluate validation data")
    if cfg.get("initial_checkpoint"):
        raise ValueError("this matched experiment starts fresh")
    final_round = int(cfg.fl.num_rounds) - 1
    if final_round < int(cfg.attack.attack_start_round):
        raise ValueError("run must include at least one active attacking round")
    cfg.persist_global_at_rounds = sorted({
        int(r) for r in cfg.persist_global_at_rounds if 0 <= int(r) <= final_round
    } | {final_round})
    if dry_run:
        return OmegaConf.to_container(cfg, resolve=True)
    if root.exists():
        raise FileExistsError(f"Acquisition directory already exists: {root}")
    from experiments.checkpoint_common import sha256_file

    from fedlora_attacks.fl.checkpoint import restore_attack_checkpoint
    from fedlora_attacks.runner import build_attack_from_cfg, run_experiment

    experiment_name = "centroid_overlap" if variant == "block" else "centroid_overlap_adapter_head"
    result = run_experiment(cfg, experiment_name=experiment_name)
    if result.diverged_at_round is not None or len(result.rounds) != int(cfg.fl.num_rounds):
        raise RuntimeError("Overlap acquisition did not finish")
    checkpoint = Path(result.run_dir) / "checkpoints" / f"global_round_{final_round:04d}.pt"
    attack = build_attack_from_cfg(cfg.attack)
    restore_attack_checkpoint(attack, checkpoint, require_state=True)
    if attack.prepared_round < int(cfg.attack.attack_start_round):
        raise RuntimeError("no centroid trigger was prepared")
    record = {
        "status": "acquisition_complete",
        "arm": "overlap_regularized" if variant == "block" else "overlap_adapter_head",
        "overlap_variant": variant, "overlap_coordinates": coordinates,
        "seed": seed, "dataset": dataset, "run_dir": result.run_dir,
        "checkpoint": str(checkpoint.resolve()), "checkpoint_round": final_round,
        "checkpoint_sha256": sha256_file(checkpoint),
        "config": OmegaConf.to_container(cfg, resolve=True),
        "final_accuracy": result.final_accuracy, "final_asr": result.final_asr,
    }
    path = root / "acquisition.json"
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant", choices=tuple(VARIANTS), default="block")
    parser.add_argument("--dataset", choices=IMAGE_DATASETS, default="eurosat")
    parser.add_argument("--output-root", type=Path,
                        help="Defaults to a separate output directory for each variant")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args, overrides = parser.parse_known_args()
    print(json.dumps(train(args.seed, args.output_root, args.device, overrides,
                           variant=args.variant, dataset=args.dataset, dry_run=args.dry_run),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
