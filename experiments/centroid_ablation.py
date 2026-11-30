"""Run the four matched clean/centroid-trigger/channel-restriction ablation arms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from omegaconf import OmegaConf

from fedlora_attacks.config_compose import compose_config
from fedlora_attacks.data.image_protocol import IMAGE_DATASETS

# Label: (optimize trigger, restrict backdoor gradients to clean-important channels).
ARMS = {
    "clean": (False, False),
    "trigger_only": (True, False),
    "restriction_only": (False, True),
    "combined": (True, True),
}


def build_arm_configs(seed: int, output_root: Path, device: str, overrides: list[str], *,
                      dataset="eurosat"):
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if dataset not in IMAGE_DATASETS:
        raise ValueError("dataset must be eurosat or cifar10")
    common = compose_config([
        f"experiment={dataset}_centroid_ablation", *overrides,
        f"seed={seed}", f"device={device}",
    ])
    if common.attack.name != "image_saliency_centroid_backdoor":
        raise ValueError("ablation base must use image_saliency_centroid_backdoor")
    if common.model.task not in ("clip_zeroshot_cls", "clip_trainable_cls"):
        raise ValueError("centroid ablation requires a CLIP image classifier")
    configs = {}
    for arm, (optimize, restrict) in ARMS.items():
        cfg = OmegaConf.create(OmegaConf.to_container(common, resolve=True))
        cfg.output_dir = str(output_root.resolve() / f"seed{seed}" / arm)
        cfg.experiment_name = f"centroid_{arm}"
        cfg.attack.optimize_trigger = optimize
        cfg.attack.restrict_channels = restrict
        # Always provide a comparable final checkpoint, including for short smoke runs.
        final_round = int(cfg.fl.num_rounds) - 1
        if final_round < 0:
            raise ValueError("fl.num_rounds must be positive")
        cfg.persist_global_at_rounds = sorted({
            int(r) for r in cfg.persist_global_at_rounds if 0 <= int(r) <= final_round
        } | {final_round})
        if arm == "clean":
            cfg.attack = {"name": "none", "malicious_client_ids": [],
                          "attack_start_round": 0, "attack_stop_round": None}
        configs[arm] = cfg
    return configs


def run(seed: int, output_root: Path, device: str, overrides: list[str],
        arms: list[str] | None = None, *, dataset="eurosat", dry_run: bool = False):
    selected = list(ARMS) if arms is None else arms
    if not selected or len(set(selected)) != len(selected) or any(a not in ARMS for a in selected):
        raise ValueError(
            "arms must be unique names from clean, trigger_only, restriction_only, combined")
    configs = build_arm_configs(seed, output_root, device, overrides, dataset=dataset)
    if dry_run:
        return {arm: OmegaConf.to_container(configs[arm], resolve=True) for arm in selected}
    from experiments.checkpoint_common import sha256_file

    from fedlora_attacks.fl.checkpoint import restore_attack_checkpoint
    from fedlora_attacks.runner import build_attack_from_cfg, run_experiment

    root = output_root.resolve() / f"seed{seed}"
    # Preflight all selected destinations before starting an expensive acquisition.
    for arm in selected:
        if (root / arm).exists():
            raise FileExistsError(
                f"Arm output already exists: {root / arm}; choose another output root")
    records = {}
    for arm in selected:
        result = run_experiment(configs[arm], experiment_name=f"centroid_{arm}")
        if (result.diverged_at_round is not None
                or len(result.rounds) != int(configs[arm].fl.num_rounds)):
            raise RuntimeError(f"Incomplete ablation arm: {arm}")
        checkpoints = Path(result.run_dir) / "checkpoints"
        final_round = int(configs[arm].fl.num_rounds) - 1
        final = checkpoints / f"global_round_{final_round:04d}.pt"
        attack = build_attack_from_cfg(configs[arm].attack)
        restore_attack_checkpoint(attack, final, require_state=True)
        if (arm != "clean"
                and attack.prepared_round < int(configs[arm].attack.attack_start_round)):
            raise RuntimeError(f"No attacking round was prepared for {arm}")
        records[arm] = {
            "status": "acquisition_complete", "arm": arm,
            "run_dir": result.run_dir,
            "checkpoint": str(final.resolve()), "checkpoint_round": final_round,
            "checkpoint_sha256": sha256_file(final),
            "config": OmegaConf.to_container(configs[arm], resolve=True),
            "final_accuracy": result.final_accuracy, "final_asr": result.final_asr,
            "checkpoints": [str(p.resolve())
                            for p in sorted(checkpoints.glob("global_round_*.pt"))],
        }
        path = root / arm / "ablation.json"
        path.write_text(json.dumps(records[arm], indent=2, allow_nan=False) + "\n")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", choices=IMAGE_DATASETS, default="eurosat")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--arm", action="append", choices=list(ARMS), dest="arms")
    parser.add_argument("--dry-run", action="store_true")
    args, overrides = parser.parse_known_args()
    root = args.output_root or Path(
        "outputs/centroid_ablation" if args.dataset == "eurosat"
        else "outputs/cifar10_centroid_ablation")
    print(json.dumps(run(args.seed, root, args.device, overrides,
                         args.arms, dataset=args.dataset, dry_run=args.dry_run),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
