"""PURE adaptation for AG News BERT: head pruning plus attention normalization.

The paper prunes heads from a poisoned pre-trained BERT before downstream
fine-tuning. Here the saved checkpoint is already task-specific, so the same
head criterion and attention penalty are applied directly to its LoRA and
classifier parameters. This adaptation is recorded in the output.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from experiments.stage1_mask_pilot import score
from experiments.stage1_pruning_baselines import (
    BUDGETS_PP,
    reconstruct,
    restore_trainable,
    trainable_snapshot,
)
from experiments.checkpoint_common import sha256_file, source_config

from fedlora_attacks.analysis.mask_data import Population, approved_populations
from fedlora_attacks.defenses.pruning_baselines import clean_batches, clean_metrics
from fedlora_attacks.defenses.pure_heads import (
    BertHeadMasker,
    attention_norm_penalty,
    attention_variances,
)


def _select(points, baseline):
    selected = {}
    for budget in BUDGETS_PP:
        feasible = [point for point in points if
                    point["clean"]["clean_accuracy"] is not None and
                    baseline["clean_accuracy"] - point["clean"]["clean_accuracy"]
                    <= budget / 100 + 1e-9]
        chosen = max(feasible, key=lambda p: (p["pruned_count"],
                                              -p["clean"]["clean_loss"]))
        selected[str(budget)] = chosen["heads"]
    return selected


def _fit(model, fit, device, masker, coefficients, *, epochs, lr, mu, seed):
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW([p for p in model.model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=0)
    model.model.train()
    for epoch in range(epochs):
        for batch in clean_batches(fit, 32, seed=seed + epoch):
            encoded = model.encode(batch.features, device)
            labels = torch.tensor(batch.labels, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            output = model.model(**encoded, output_attentions=True)
            clean_loss = F.cross_entropy(output.logits.float(), labels)
            norm = attention_norm_penalty(output.attentions,
                                          encoded["attention_mask"],
                                          masker.pruned, coefficients)
            (clean_loss + mu * norm).backward()
            optimizer.step()
    model.model.eval()


def develop(checkpoint: Path, output_dir: Path, device: str, *, epochs: int = 3,
            lr: float = 2e-5, mu: float = 0.15) -> Path:
    path = output_dir / "development.json"
    if path.exists():
        raise FileExistsError(path)
    cfg = source_config(checkpoint)
    if str(cfg.data.name) != "ag_news":
        raise ValueError("PURE is scheduled only for AG News BERT")
    model, data, attack = reconstruct(checkpoint, device)
    fit, selection = approved_populations(data)
    output_dir.mkdir(parents=True, exist_ok=True)
    with BertHeadMasker(model) as masker:
        variance = attention_variances(model, fit, device)
        ranked = sorted(((float(value), layer, head)
                         for layer, values in enumerate(variance)
                         for head, value in enumerate(values)),
                        key=lambda entry: (entry[0], entry[1], entry[2]))
        coefficients = [-math.log2(max(1e-12, float(vector.sqrt().mean())))
                        for vector in variance]
        baseline_clean = clean_metrics(model, selection, device)
        points = []
        for count in range(len(ranked) + 1):
            heads = [[layer, head] for _, layer, head in ranked[:count]]
            masker.set_pruned(heads)
            current = clean_metrics(model, selection, device)
            points.append({"pruned_count": count, "heads": heads, "clean": current})
            if count % 12 == 0:
                print(f"PURE: evaluated {count}/{len(ranked)} heads", flush=True)
        selected = _select(points, baseline_clean)
        original_state = trainable_snapshot(model)
        selected_metrics = {}
        trained = {}
        for budget, heads in selected.items():
            masker.set_pruned(heads)
            key = json.dumps(heads)
            selected_metrics[budget] = {"pruning_only": score(
                model, attack, selection, device, data.num_labels)}
            if key not in trained:
                restore_trainable(model, original_state)
                _fit(model, fit, device, masker, coefficients,
                     epochs=epochs, lr=lr, mu=mu, seed=42)
                state_path = output_dir / f"pure_finetuned_{len(trained)}.pt"
                torch.save(trainable_snapshot(model), state_path)
                trained[key] = str(state_path.resolve())
            else:
                restore_trainable(model, torch.load(trained[key], map_location="cpu",
                                                    weights_only=True))
            masker.set_pruned(heads)
            selected_metrics[budget]["pure"] = score(
                model, attack, selection, device, data.num_labels)
            selected_metrics[budget]["fine_tuned_state"] = trained[key]
            restore_trainable(model, original_state)
        report = {
            "status": "development_complete", "method": "pure",
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": sha256_file(checkpoint),
            "task": str(cfg.data.name), "attack": str(cfg.attack.name),
            "fit_population": fit.record(), "selection_population": selection.record(),
            "fit_input_provenance": "clean_only",
            "mask_selection_input_provenance": "clean_only",
            "baseline_selection_clean": baseline_clean,
            "budgets_pp": BUDGETS_PP, "ranked_heads": [[layer, head] for _, layer, head in ranked],
            "head_variance": [vector.tolist() for vector in variance],
            "layer_coefficients": coefficients,
            "points": points, "selected_heads": selected,
            "selected_development_metrics": selected_metrics,
            "method_details": {"epochs": epochs, "lr": lr, "mu": mu,
                               "valid_token_variance": True,
                               "task_specific_checkpoint_adaptation": True},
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
        raise ValueError("checkpoint changed after PURE development")
    model, data, attack = reconstruct(checkpoint, device, test=True)
    population = Population("text", data.test_texts,
                            [int(x) for x in data.test_labels],
                            "ag_news_reserved_test", list(range(len(data.test_labels))))
    if len(population) != 500:
        raise ValueError("AG News test split must have 500 examples")
    original_state = trainable_snapshot(model)
    baseline = score(model, attack, population, device, data.num_labels)
    results = {}
    cache = {}
    with BertHeadMasker(model) as masker:
        for budget, heads in dev["selected_heads"].items():
            key = json.dumps(heads)
            if key not in cache:
                masker.set_pruned(heads)
                cache[key] = {"pruning_only": score(
                    model, attack, population, device, data.num_labels)}
            pruning_only = cache[key]["pruning_only"]
            state_path = dev["selected_development_metrics"][budget]["fine_tuned_state"]
            if state_path not in cache[key]:
                restore_trainable(model, torch.load(state_path, map_location="cpu",
                                                    weights_only=True))
                masker.set_pruned(heads)
                cache[key][state_path] = score(
                    model, attack, population, device, data.num_labels)
                restore_trainable(model, original_state)
            pure = cache[key][state_path]
            results[budget] = {"heads": heads, "pruned_count": len(heads),
                               "pruning_only": pruning_only, "pure": pure}
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"status": "heldout_complete", "method": "pure",
              "development_path": str(development_path.resolve()),
              "development_sha256": sha256_file(development_path),
              "checkpoint_sha256": dev["checkpoint_sha256"],
              "test_population": population.record(), "baseline": baseline,
              "results": results}
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    development = subparsers.add_parser("develop")
    development.add_argument("checkpoint", type=Path)
    development.add_argument("--output-dir", type=Path, required=True)
    development.add_argument("--device", default="cuda")
    development.add_argument("--epochs", type=int, default=3)
    development.add_argument("--lr", type=float, default=2e-5)
    development.add_argument("--mu", type=float, default=0.15)
    final = subparsers.add_parser("final")
    final.add_argument("development", type=Path)
    final.add_argument("--output-dir", type=Path, required=True)
    final.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command == "develop":
        result = develop(args.checkpoint, args.output_dir, args.device,
                         epochs=args.epochs, lr=args.lr, mu=args.mu)
    else:
        result = final_evaluation(args.development, args.output_dir, args.device)
    print(result)


if __name__ == "__main__":
    main()
