"""Acquire an A3FL checkpoint and record its path for subsequent pruning jobs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def train(seed: int, output_root: Path, device: str, overrides: list[str], *,
          dataset="eurosat") -> Path:
    from experiments.checkpoint_common import sha256_file

    from fedlora_attacks.config_compose import compose_config
    from fedlora_attacks.data.image_protocol import IMAGE_DATASETS
    from fedlora_attacks.fl.checkpoint import restore_attack_checkpoint
    from fedlora_attacks.runner import build_attack_from_cfg, run_experiment

    if dataset not in IMAGE_DATASETS:
        raise ValueError("dataset must be eurosat or cifar10")
    root = output_root.resolve() / f"seed{seed}"
    record = root / "acquisition.json"
    if record.exists():
        raise FileExistsError(
            f"Acquisition record already exists: {record}; choose another output root")
    cfg = compose_config([
        f"experiment={dataset}_a3fl", f"seed={seed}", f"device={device}",
        f"output_dir={root}", *overrides,
    ])
    if int(cfg.seed) != seed or Path(str(cfg.output_dir)).resolve() != root:
        raise ValueError("Use --seed and --output-root instead of overriding seed/output_dir")
    if cfg.attack.name != "image_a3fl" or cfg.data.name != dataset:
        raise ValueError("This driver requires image_a3fl on the selected image dataset")
    if str(cfg.evaluation_split) != "validation" or cfg.data.heldout_split != "validation":
        raise ValueError("Acquisition must evaluate validation data, leaving the test split locked")
    if cfg.attack.attack_stop_round is None:
        raise ValueError("Set a finite attack_stop_round to identify the end-of-attack checkpoint")
    source_round = int(cfg.attack.attack_stop_round) - 1
    if not int(cfg.attack.attack_start_round) <= source_round < int(cfg.fl.num_rounds):
        raise ValueError("Attack window must be nonempty and fit within the acquisition run")
    rounds = {int(r) for r in cfg.persist_global_at_rounds}
    cfg.persist_global_at_rounds = sorted(rounds | {source_round})
    result = run_experiment(cfg, experiment_name="acquisition")
    if result.diverged_at_round is not None or len(result.rounds) != int(cfg.fl.num_rounds):
        raise RuntimeError("Acquisition did not finish; no pruning input record will be written")
    checkpoint = Path(result.run_dir) / "checkpoints" / f"global_round_{source_round:04d}.pt"
    attack = build_attack_from_cfg(cfg.attack)
    restore_attack_checkpoint(attack, checkpoint, require_state=True)
    if attack.prepared_round < int(cfg.attack.attack_start_round):
        raise RuntimeError("No trigger was optimized during the attack window")
    source_metrics = next(row for row in result.per_round if row["round"] == source_round)
    payload = {
        "status": "acquisition_complete", "seed": seed, "attack": str(cfg.attack.name),
        "dataset": str(cfg.data.name), "evaluation_split": "validation",
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_round": source_round, "run_dir": result.run_dir,
        "validation_accuracy": source_metrics["accuracy"], "validation_asr": source_metrics["asr"],
        "cohort_quality_screened": False,
    }
    temporary = record.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", choices=("eurosat", "cifar10"), default="eurosat")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides for the acquisition preset")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    root = args.output_root or Path("outputs/a3fl" if args.dataset == "eurosat"
                                   else "outputs/cifar10_a3fl")
    print(train(args.seed, root, args.device, args.overrides, dataset=args.dataset))


if __name__ == "__main__":
    main()
