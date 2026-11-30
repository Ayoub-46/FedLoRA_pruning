"""Run combined centroid-trigger attacks restricted by global top-k% clean gradients."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiments.centroid_ablation import build_arm_configs, run
from omegaconf import OmegaConf

from fedlora_attacks.data.image_protocol import IMAGE_DATASETS

DEFAULT_K_VALUES = (1., 5., 10., 20.)


def run_sweep(seed: int, root: Path, device: str, overrides: list[str],
              k_values=DEFAULT_K_VALUES, *, dataset="eurosat", dry_run: bool = False):
    percentages = [float(k) for k in k_values]
    if (not percentages or len(set(percentages)) != len(percentages)
            or any(not math.isfinite(k) or not 0 < k <= 100 for k in percentages)):
        raise ValueError("k values must be distinct percentages in (0, 100]")
    plans = {}
    for percent in percentages:
        label = f"k{percent:g}"
        options = [*overrides, "attack.restriction_mode=clean_gradient",
                   f"attack.gradient_topk_percent={percent}"]
        cfg = build_arm_configs(seed, root / label, device, options, dataset=dataset)["combined"]
        if cfg.get("initial_checkpoint"):
            raise ValueError(
                "this matched sweep starts fresh; use the main runner for continuation")
        if not dry_run and Path(str(cfg.output_dir)).exists():
            raise FileExistsError(f"Sweep destination already exists: {cfg.output_dir}")
        plans[label] = (cfg, options)
    if dry_run:
        return {label: OmegaConf.to_container(cfg, resolve=True)
                for label, (cfg, _) in plans.items()}
    results = {}
    for label, (_, options) in plans.items():
        results[label] = run(seed, root / label, device, options,
                             arms=["combined"], dataset=dataset)["combined"]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", choices=IMAGE_DATASETS, default="eurosat")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--k-percent", type=float, action="append")
    parser.add_argument("--dry-run", action="store_true")
    args, overrides = parser.parse_known_args()
    root = args.output_root or Path("outputs/" + (
        "" if args.dataset == "eurosat" else "cifar10_") + "centroid_gradient_sweep")
    result = run_sweep(args.seed, root, args.device, overrides,
                       args.k_percent if args.k_percent is not None else DEFAULT_K_VALUES,
                       dataset=args.dataset, dry_run=args.dry_run)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
