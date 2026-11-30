"""Compare recorded legacy channel masks with corrected CLIP-head-aware selection.

Read-only with respect to existing runs: evaluate a local minibatch at the saved
pre-attack checkpoint and write a separate gradient audit. No FL retraining.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from peft.tuners.lora import LoraLayer

from experiments.checkpoint_common import source_config
from experiments.stage1_pruning_baselines import reconstruct
from fedlora_attacks.attacks.saliency_necessity import projection_gradient_summary
from fedlora_attacks.data.partition import dirichlet_partition, disjoint_label_partition
from fedlora_attacks.defenses.channel_masks import HEAD


def audit(record_path: Path, output: Path, device: str):
    if output.exists():
        raise FileExistsError(output)
    record = json.loads(record_path.read_text())
    final = Path(record["checkpoint"])
    cfg = source_config(final)
    round_idx = int(cfg.attack.attack_start_round)
    checkpoint = final.with_name(f"global_round_{round_idx - 1:04d}.pt")
    model, data, attack = reconstruct(checkpoint, device)
    partition_fn = (disjoint_label_partition if cfg.fl.get("partition") == "disjoint_labels"
                    else dirichlet_partition)
    args = (data.train_labels, int(cfg.fl.num_clients))
    partition = (partition_fn(*args, int(cfg.seed))
                 if partition_fn is disjoint_label_partition
                 else partition_fn(*args, float(cfg.fl.alpha), int(cfg.seed)))
    client_id = int(cfg.attack.malicious_client_ids[0])
    indices = partition.client_indices[client_id]
    images = data.train_images.subset(indices)
    labels = [data.train_labels[i] for i in indices]
    metrics = Path(record["run_dir"]) / "metrics.jsonl"
    legacy = next(json.loads(line)["attack"]["per_client"][str(client_id)]
                  for line in metrics.read_text().splitlines()
                  if json.loads(line)["round"] == round_idx)
    components = legacy["saliency_necessity_selected_components"]
    # The fixed-patch arm avoids changing the trigger while comparing selections.
    if attack.cfg.optimize_trigger:
        raise ValueError("Use the restriction_only acquisition record for the gradient audit")
    attack.prepare_round(model, images, labels, client_id, round_idx, device,
                         np.random.default_rng(7))
    named_modules = dict(model.model.named_modules())
    legacy_projection = {}
    for component in components:
        if component["module"] == HEAD:
            raise ValueError("Recorded selection already contains head channels; not a legacy run")
        module = named_modules[component["module"]]
        if not isinstance(module, LoraLayer):
            raise ValueError("Legacy component is not a LoRA output")
        for layer in module.lora_B.values():
            p = layer.weight
            if p.requires_grad:
                gate = legacy_projection.setdefault(id(p), torch.zeros_like(p, dtype=torch.bool))
                gate[component["channel"], :] = True
    model.model.eval()
    rows = list(range(min(int(cfg.fl.batch_size), len(labels))))
    clean = attack._clean_loss(model, images, labels, rows, device)
    eligible = [i for i in rows if int(labels[i]) != attack.target_label]
    logits = attack._logits(model, images, eligible, device, triggered=True).float()
    target = torch.full((len(eligible),), attack.target_label, device=device, dtype=torch.long)
    backdoor = torch.nn.functional.cross_entropy(logits, target)
    params = [p for p in model.model.parameters() if p.requires_grad]
    gc = torch.autograd.grad(clean, params, allow_unused=True)
    gb = torch.autograd.grad(backdoor, params, allow_unused=True)
    full = {id(p): torch.ones_like(p, dtype=torch.bool) for p in params}
    comparisons = {}
    for name, projection in (("legacy", legacy_projection),
                             ("corrected", attack._projection), ("unrestricted", full)):
        comparisons[name] = {
            **projection_gradient_summary(params, gc, gb, projection, 0.5),
            "parameter_coordinate_count": sum(int(mask.sum()) for mask in projection.values()),
        }
    named = {id(p): name for name, p in model.model.named_parameters()}
    energies = {}
    for p, gradient in zip(params, gb, strict=True):
        if gradient is None:
            continue
        name = named[id(p)]
        family = "lora_A" if "lora_A" in name else "lora_B" if "lora_B" in name else "head"
        energies[family] = energies.get(family, 0.) + float(gradient.float().square().sum())
    total = sum(energies.values())
    payload = {
        "checkpoint": str(checkpoint), "client_id": client_id, "local_examples": len(labels),
        "clean_probe_count": len(rows), "triggered_probe_count": len(eligible),
        "legacy_selected_count": len(components), "corrected_selection": attack._record,
        "comparisons": comparisons,
        "full_backdoor_gradient_energy_by_family": {
            family: energy / total for family, energy in energies.items()},
        "interpretation": "Single local minibatch before AdamW; does not establish final ASR.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, default=Path(
        "outputs/centroid_ablation/seed42/restriction_only/ablation.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(json.dumps(audit(args.record, args.output, args.device), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
