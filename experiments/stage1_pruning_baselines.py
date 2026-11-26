"""Develop and evaluate clean-only FP, ANP, and IMS pruning baselines.

Development uses the approved fitting and selection populations. Triggered
examples are evaluated only after clean-only mask selection. The held-out
test split is reconstructed only by the separate ``final`` command.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from experiments.stage1_mask_pilot import score
from experiments.checkpoint_common import build_diagnostic_model, sha256_file, source_config

from fedlora_attacks.analysis.mask_data import Population, approved_populations
from fedlora_attacks.defenses.channel_masks import SETTINGS, ChannelMasker, Component
from fedlora_attacks.defenses.pruning_baselines import (
    anp_ranking,
    clean_batches,
    clean_logits,
    clean_metrics,
    fine_pruning_ranking,
    ims_ranking,
)
from fedlora_attacks.fl.checkpoint import (
    frozen_base_sha256,
    load_global_checkpoint,
    load_global_checkpoint_context,
    validate_global_checkpoint,
)

BUDGETS_PP = (0, 0.5, 1, 2, 5)
COUNT_GRID = (0, 16, 32, 64, 128, 256, 512, 1024, 2048,
              4096, 8192, 16384, 32768, 65536)


def reconstruct(checkpoint: Path, device: str, *, test: bool = False):
    cfg = source_config(checkpoint)
    torch.set_num_threads(int(cfg.get("torch_num_threads", 4)))
    if test and str(cfg.data.name) == "eurosat":
        cfg.data.heldout_split = "test"
    model, data, attack = build_diagnostic_model(cfg, device)
    context = load_global_checkpoint_context(checkpoint)
    if frozen_base_sha256(model) != context["frozen_base_sha256"]:
        raise ValueError("checkpoint frozen backbone hash mismatch")
    _, adapters, head = load_global_checkpoint(checkpoint)
    validate_global_checkpoint(model, adapters, head)
    model.set_adapters(adapters)
    model.set_head_state(head)
    model.model.eval()
    return model, data, attack


def trainable_snapshot(model) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().clone()
            for name, value in model.model.named_parameters() if value.requires_grad}


def restore_trainable(model, snapshot: dict[str, torch.Tensor]):
    named = dict(model.model.named_parameters())
    if set(snapshot) != {name for name, p in named.items() if p.requires_grad}:
        raise ValueError("trainable parameter inventory differs from saved state")
    with torch.no_grad():
        for name, value in snapshot.items():
            named[name].copy_(value.to(device=named[name].device, dtype=named[name].dtype))


def clean_fine_tune(model, fit: Population, device: str, *, epochs: int,
                    lr: float, batch_size: int, seed: int):
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW([p for p in model.model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=0)
    model.model.train()
    for epoch in range(epochs):
        for batch in clean_batches(fit, batch_size, seed=seed + epoch):
            labels = torch.tensor(batch.labels, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(clean_logits(model, batch, device), labels).backward()
            optimizer.step()
    model.model.eval()


def counts_for(size: int):
    counts = [count for count in COUNT_GRID if count <= size]
    if size not in counts:
        counts.append(size)
    return counts


def choose_by_clean_budget(points: list[dict], baseline: dict) -> dict:
    """Choose the most pruning that preserves the declared clean budget."""
    selected = {}
    for budget in BUDGETS_PP:
        feasible = [p for p in points if p["clean"]["clean_accuracy"] is not None and
                    baseline["clean_accuracy"] - p["clean"]["clean_accuracy"]
                    <= budget / 100 + 1e-9]
        chosen = max(feasible, key=lambda p: (p["masked_count"],
                                              -p["clean"]["clean_loss"]))
        selected[str(budget)] = chosen["components"]
    return selected


def develop(checkpoint: Path, method: str, setting: str, output_dir: Path,
            device: str, *, anp_steps: int, ims_init_steps: int,
            ims_outer_steps: int, ims_inner_steps: int,
            fine_tune_epochs: int, fine_tune_lr: float) -> Path:
    if method not in ("fp", "anp", "ims") or setting not in SETTINGS:
        raise ValueError("unknown method or gate setting")
    cfg = source_config(checkpoint)
    if method == "ims" and str(cfg.data.name) != "eurosat":
        raise ValueError("IMS baseline is scheduled only for EuroSAT")
    path = output_dir / "development.json"
    if path.exists():
        raise FileExistsError(path)
    model, data, attack = reconstruct(checkpoint, device)
    fit, selection = approved_populations(data)
    baseline_clean = clean_metrics(model, selection, device)
    output_dir.mkdir(parents=True, exist_ok=True)
    with ChannelMasker(model, setting) as masks:
        if method == "fp":
            ranked = fine_pruning_ranking(model, masks, fit, device)
            method_details = {"score": "ascending mean absolute clean activation",
                              "signed_transformer_adaptation": True}
        elif method == "anp":
            ranked = anp_ranking(model, masks, fit, device, steps=anp_steps)
            method_details = {"steps": anp_steps, "alpha": 0.2, "epsilon": 0.4,
                              "lr": 0.01, "output_gate_adaptation": True}
        else:
            ranked, native = ims_ranking(
                model, masks, fit, device, init_steps=ims_init_steps,
                outer_steps=ims_outer_steps, inner_steps=ims_inner_steps)
            torch.save(native, output_dir / "ims_native_mask.pt")
            method_details = {"init_steps": ims_init_steps,
                              "outer_steps": ims_outer_steps,
                              "inner_steps": ims_inner_steps,
                              "epsilon_normalized_pixels": 1.0,
                              "sharpness": 20.0,
                              "native_mask_path": str(
                                  (output_dir / "ims_native_mask.pt").resolve()),
                              "output_gate_adaptation": True}
        points = []
        for count in counts_for(len(ranked)):
            components = ranked[:count]
            masks.set_zeros(components)
            current = clean_metrics(model, selection, device)
            points.append({"masked_count": count,
                           "components": [item.to_json() for item in components],
                           "clean": current})
            print(f"{method} {setting}: evaluated {count} deletions", flush=True)
        selected = choose_by_clean_budget(points, baseline_clean)
        selected_development = {}
        original_state = trainable_snapshot(model)
        fine_tuned = {}
        for budget, serialized in selected.items():
            components = [Component(**item) for item in serialized]
            masks.set_zeros(components)
            selected_development[budget] = score(model, attack, selection, device,
                                                 data.num_labels)
            if method == "fp":
                key = json.dumps(serialized, sort_keys=True)
                if key not in fine_tuned:
                    restore_trainable(model, original_state)
                    masks.set_zeros(components)
                    clean_fine_tune(model, fit, device, epochs=fine_tune_epochs,
                                    lr=fine_tune_lr, batch_size=32, seed=42)
                    state_path = output_dir / f"fp_finetuned_{len(fine_tuned)}.pt"
                    torch.save(trainable_snapshot(model), state_path)
                    fine_tuned[key] = str(state_path.resolve())
                restore_trainable(model, torch.load(fine_tuned[key], map_location="cpu",
                                                    weights_only=True))
                masks.set_zeros(components)
                selected_development[budget]["fine_tuned"] = score(
                    model, attack, selection, device, data.num_labels)
                selected_development[budget]["fine_tuned_state"] = fine_tuned[key]
                restore_trainable(model, original_state)
        native_development = None
        if method == "ims":
            masks.set_soft_gates({name: value.to(device) for name, value in native.items()})
            native_clean = clean_metrics(model, selection, device)
            native_development = (
                score(model, attack, selection, device, data.num_labels)
                if native_clean["clean_accuracy"] is not None
                else native_clean)
        masks.set_zeros([])
        report = {
            "status": "development_complete", "method": method, "setting": setting,
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": sha256_file(checkpoint),
            "task": str(cfg.data.name), "attack": str(cfg.attack.name),
            "fit_population": fit.record(), "selection_population": selection.record(),
            "mask_family": masks.describe(), "fit_input_provenance": "clean_only",
            "mask_selection_input_provenance": "clean_only",
            "budgets_pp": BUDGETS_PP, "baseline_selection_clean": baseline_clean,
            "method_details": method_details, "points": points,
            "selected_masks": selected,
            "selected_development_metrics": selected_development,
            "native_development_metrics": native_development,
        }
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path


def final_evaluation(development_path: Path, output_dir: Path, device: str) -> Path:
    path = output_dir / "final.json"
    if path.exists():
        raise FileExistsError(path)
    dev = json.loads(development_path.read_text())
    if dev["status"] != "development_complete":
        raise ValueError("development is incomplete")
    checkpoint = Path(dev["checkpoint"])
    if sha256_file(checkpoint) != dev["checkpoint_sha256"]:
        raise ValueError("checkpoint changed after development")
    model, data, attack = reconstruct(checkpoint, device, test=True)
    if data.modality == "image":
        population = Population("image", data.test_images,
                                [int(x) for x in data.test_labels],
                                "eurosat_test", list(range(len(data.test_labels))))
        if len(population) != 5400:
            raise ValueError("EuroSAT test split must have 5,400 images")
    else:
        population = Population("text", data.test_texts,
                                [int(x) for x in data.test_labels],
                                "ag_news_reserved_test", list(range(len(data.test_labels))))
        if len(population) != 500:
            raise ValueError("AG News test split must have 500 examples")
    original_state = trainable_snapshot(model)
    baseline = score(model, attack, population, device, data.num_labels)
    results = {}
    cache = {}
    with ChannelMasker(model, dev["setting"]) as masks:
        for budget, serialized in dev["selected_masks"].items():
            components = [Component(**item) for item in serialized]
            key = json.dumps(serialized, sort_keys=True)
            if key not in cache:
                masks.set_zeros(components)
                cache[key] = {"pruning_only": score(
                    model, attack, population, device, data.num_labels)}
            metrics = cache[key]["pruning_only"]
            entry = {"components": serialized, "masked_count": len(components),
                     "pruning_only": metrics}
            if dev["method"] == "fp":
                state_path = dev["selected_development_metrics"][budget]["fine_tuned_state"]
                if state_path not in cache[key]:
                    state = torch.load(state_path, map_location="cpu", weights_only=True)
                    restore_trainable(model, state)
                    masks.set_zeros(components)
                    cache[key][state_path] = score(
                        model, attack, population, device, data.num_labels)
                    restore_trainable(model, original_state)
                entry["fine_tuned"] = cache[key][state_path]
            results[budget] = entry
        native_metrics = None
        if (dev["method"] == "ims" and
                dev["native_development_metrics"]["clean_accuracy"] is not None):
            native = torch.load(dev["method_details"]["native_mask_path"],
                                map_location="cpu", weights_only=True)
            masks.set_soft_gates({name: value.to(device) for name, value in native.items()})
            native_clean = clean_metrics(model, population, device)
            native_metrics = (score(model, attack, population, device, data.num_labels)
                              if native_clean["clean_accuracy"] is not None else native_clean)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"status": "heldout_complete", "method": dev["method"],
              "setting": dev["setting"], "development_path": str(development_path.resolve()),
              "development_sha256": sha256_file(development_path),
              "checkpoint_sha256": dev["checkpoint_sha256"],
              "test_population": population.record(), "baseline": baseline,
              "results": results, "native_soft_mask": native_metrics}
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    dev = subparsers.add_parser("develop")
    dev.add_argument("checkpoint", type=Path)
    dev.add_argument("--method", choices=("fp", "anp", "ims"), required=True)
    dev.add_argument("--setting", choices=SETTINGS, required=True)
    dev.add_argument("--output-dir", type=Path, required=True)
    dev.add_argument("--device", default="cuda")
    dev.add_argument("--anp-steps", type=int, default=1000)
    dev.add_argument("--ims-init-steps", type=int, default=100)
    dev.add_argument("--ims-outer-steps", type=int, default=200)
    dev.add_argument("--ims-inner-steps", type=int, default=3)
    dev.add_argument("--fine-tune-epochs", type=int, default=3)
    dev.add_argument("--fine-tune-lr", type=float, default=2e-5)
    final = subparsers.add_parser("final")
    final.add_argument("development", type=Path)
    final.add_argument("--output-dir", type=Path, required=True)
    final.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "develop":
        result = develop(args.checkpoint, args.method, args.setting, args.output_dir,
                         args.device, anp_steps=args.anp_steps,
                         ims_init_steps=args.ims_init_steps,
                         ims_outer_steps=args.ims_outer_steps,
                         ims_inner_steps=args.ims_inner_steps,
                         fine_tune_epochs=args.fine_tune_epochs,
                         fine_tune_lr=args.fine_tune_lr)
    else:
        result = final_evaluation(args.development, args.output_dir, args.device)
    print(result)


if __name__ == "__main__":
    main()
