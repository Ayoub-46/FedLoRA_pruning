"""One entry point for projection, CLIP-block, and BERT-head pruning defenses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    develop = commands.add_parser(
        "develop", help="Fit/select on validation data (trigger_aware also uses the known trigger)"
    )
    develop.add_argument("checkpoint", type=Path)
    develop.add_argument("--method", choices=("fp", "anp", "ims", "pure", "trigger_aware"),
                         required=True)
    develop.add_argument("--coordinates", choices=("projection", "clip_block", "bert_head"))
    develop.add_argument("--setting", choices=("whole_model", "adapter_only", "adapter_and_head"))
    develop.add_argument("--anp-steps", type=int)
    develop.add_argument("--ims-init-steps", type=int, default=100)
    develop.add_argument("--ims-outer-steps", type=int, default=200)
    develop.add_argument("--ims-inner-steps", type=int)
    develop.add_argument("--fine-tune-epochs", type=int, default=3)
    develop.add_argument("--fine-tune-lr", type=float, default=2e-5)
    develop.add_argument("--clean-budget-pp", type=float, default=1.0,
                         help="Trigger-aware clean-accuracy damage budget in percentage points")
    develop.add_argument("--probe-batch-size", type=int, default=16)
    develop.add_argument("--mask-counts", type=int, nargs="+", default=(16, 64, 256, 1024, 2048))
    develop.add_argument("--clean-penalties", type=float, nargs="+", default=(0.0, 1.0, 3.0))
    develop.add_argument("--mask-scopes", nargs="+",
                         choices=("adapter_only", "adapter_and_head", "head_only", "whole_model"),
                         help="Trigger-aware search scopes; defaults to all four")
    final = commands.add_parser("final", help="Evaluate the frozen development selection")
    final.add_argument("development", type=Path)
    for command in (develop, final):
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "final":
        report = json.loads(args.development.read_text())
        if report.get("coordinates") == "clip_block":
            from experiments.block_pruning import final_evaluation
        elif report["method"] == "pure":
            from experiments.stage1_pure_baseline import final_evaluation
        elif report["method"] == "trigger_aware":
            from experiments.trigger_aware_pruning import final_evaluation
        else:
            from experiments.stage1_pruning_baselines import final_evaluation
        print(final_evaluation(args.development, args.output_dir, args.device))
        return
    coordinates = args.coordinates or ("bert_head" if args.method == "pure" else "projection")
    if args.fine_tune_epochs < 0:
        parser.error("--fine-tune-epochs must be non-negative")
    if (args.method == "pure") != (coordinates == "bert_head"):
        parser.error(
            "PURE requires bert_head coordinates; fp/anp/ims require projection or clip_block"
        )
    if coordinates != "projection" and args.setting is not None:
        parser.error("--setting applies only to projection coordinates")
    if args.method == "trigger_aware" and coordinates != "projection":
        parser.error("trigger_aware requires projection coordinates")
    if args.method == "trigger_aware" and args.setting and args.mask_scopes:
        parser.error("Use either --setting or --mask-scopes for trigger_aware")
    if args.method == "trigger_aware":
        from experiments.trigger_aware_pruning import develop as run

        from fedlora_attacks.defenses.trigger_aware import DEFAULT_SCOPES, TriggerAwarePruningConfig

        scopes = tuple(args.mask_scopes or ((args.setting,) if args.setting else DEFAULT_SCOPES))
        try:
            config = TriggerAwarePruningConfig(
                clean_budget_pp=args.clean_budget_pp, probe_batch_size=args.probe_batch_size,
                mask_counts=tuple(args.mask_counts), clean_penalties=tuple(args.clean_penalties),
                mask_scopes=scopes,
            )
        except ValueError as error:
            parser.error(str(error))
        result = run(args.checkpoint, args.output_dir, args.device, config=config)
    elif args.method == "pure":
        from experiments.stage1_pure_baseline import develop as run

        result = run(args.checkpoint, args.output_dir, args.device,
                     epochs=args.fine_tune_epochs, lr=args.fine_tune_lr)
    elif coordinates == "clip_block":
        from experiments.block_pruning import develop as run

        from fedlora_attacks.defenses.block_defenses import ANPConfig
        from fedlora_attacks.defenses.ims_vit import IMSViTConfig

        result = run(
            args.checkpoint, args.method, args.output_dir, args.device,
            anp_config=ANPConfig(steps=args.anp_steps if args.anp_steps is not None else 2000),
            ims_config=IMSViTConfig(
                init_steps=args.ims_init_steps, outer_steps=args.ims_outer_steps,
                inner_steps=args.ims_inner_steps if args.ims_inner_steps is not None else 20,
            ),
            fine_tune_epochs=args.fine_tune_epochs, fine_tune_lr=args.fine_tune_lr,
        )
    else:
        from experiments.stage1_pruning_baselines import develop as run

        result = run(
            args.checkpoint, args.method, args.setting or "whole_model",
            args.output_dir, args.device,
            anp_steps=args.anp_steps if args.anp_steps is not None else 1000,
            ims_init_steps=args.ims_init_steps, ims_outer_steps=args.ims_outer_steps,
            ims_inner_steps=args.ims_inner_steps if args.ims_inner_steps is not None else 3,
            fine_tune_epochs=args.fine_tune_epochs, fine_tune_lr=args.fine_tune_lr,
        )
    print(result)


if __name__ == "__main__":
    main()
