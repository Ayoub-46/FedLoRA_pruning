"""Shared reconstruction helpers for WP1 checkpoint experiments."""

from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from fedlora_attacks.data.base import build_federated_data, build_tokenizer
from fedlora_attacks.models.lora_wrapper import build_lora_model
from fedlora_attacks.runner import _model_spec, build_attack_from_cfg
from fedlora_attacks.utils.seeding import seed_everything


def source_config(checkpoint: Path):
    manifest = checkpoint.resolve().parent.parent / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"checkpoint has no run manifest: {checkpoint}")
    return OmegaConf.create(json.loads(manifest.read_text())["resolved_config"])


def protocol_record(cfg) -> dict:
    alpha = float(cfg.fl.alpha)
    return {
        "task": str(cfg.data.name), "backbone": str(cfg.model.get("model_name", cfg.model.kind)),
        "model_task": str(cfg.model.get("task", "seq_cls")), "rank": int(cfg.model.lora_r),
        "base_dtype": str(cfg.model.get("base_dtype", "fp32")),
        "amp": str(cfg.model.get("amp", "none")),
        "lora_alpha": float(cfg.model.lora_alpha),
        "lora_scaling": float(cfg.model.lora_alpha) / int(cfg.model.lora_r),
        "adapter_targets": list(cfg.model.target_modules),
        "client_count": int(cfg.fl.num_clients),
        "clients_per_round": cfg.fl.get("clients_per_round", None),
        "partition_alpha": "inf" if math.isinf(alpha) else alpha,
        "local_steps": cfg.fl.get("local_steps", None),
        "local_epochs": cfg.fl.get("local_epochs", None),
        "batch_size": int(cfg.fl.batch_size), "learning_rate": float(cfg.fl.lr),
        "weight_decay": float(cfg.fl.get("weight_decay", 0)),
        "aggregation": str(cfg.aggregation.name), "defense": str(cfg.defense.name),
        "attack": str(cfg.attack.name),
        "malicious_clients": list(cfg.attack.get("malicious_client_ids", [])),
        "poison_fraction": cfg.attack.get("poison_fraction", None),
        "target_label": cfg.attack.get("target_label", None),
        "trigger": cfg.attack.get("trigger", None),
        "patch_size": cfg.attack.get("patch_size", None),
        "heldout_split": cfg.data.get("heldout_split", "test"),
        "server_clean_size": cfg.data.get("server_clean_size", 0),
        "validation_size": cfg.data.get("validation_size", 0),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_diagnostic_model(cfg, device: str):
    seed_everything(int(cfg.seed))
    fed = build_federated_data(
        name=cfg.data.name, num_train=cfg.data.get("num_train"),
        num_test=cfg.data.get("num_test"), num_clients=int(cfg.fl.num_clients),
        alpha=float(cfg.fl.alpha), seed=int(cfg.seed),
        num_labels=int(cfg.data.get("num_labels", 2)),
        subsample_seed=cfg.data.get("subsample_seed"),
        max_prompt_tokens=int(cfg.model.get("max_prompt_tokens", 384)),
        partition_scheme=str(cfg.fl.get("partition", "dirichlet")),
        server_clean_size=int(cfg.data.get("server_clean_size", 0)),
        validation_size=int(cfg.data.get("validation_size", 0)),
        heldout_split=str(cfg.data.get("heldout_split", "test")),
    )
    attack = build_attack_from_cfg(cfg.attack)
    if fed.data.vocab is not None:
        for token in attack.extra_vocab():
            if token not in fed.data.vocab:
                fed.data.vocab.append(token)
    tokenizer = build_tokenizer(cfg.model.tokenizer_kind, fed.data,
                                cfg.model.get("model_name"))
    spec = _model_spec(cfg.model, cfg.model.tokenizer_kind)
    extras = {}
    if fed.data.modality == "image":
        from fedlora_attacks.models.clip_head import zeroshot_prompt_names
        extras["class_names"] = zeroshot_prompt_names(fed.data.label_names)
    model = build_lora_model(spec, tokenizer, fed.data.num_labels,
                             max_length=int(cfg.model.get("max_length", 32)),
                             **extras).to(device)
    return model, fed.data, attack


@torch.no_grad()
def diagnostic_logits(model, data, attack, device: str, n: int = 16):
    model.model.eval()
    if data.modality == "image":
        images = data.validation_images or data.test_images
        labels = data.validation_labels or data.test_labels
        rows = [i for i, label in enumerate(labels) if label != attack.target_label][:n]
        pixels = images.take(rows)
        return (model.image_logits(pixels, device).detach().float().cpu(),
                model.image_logits(attack.apply_image_trigger(pixels), device)
                .detach().float().cpu())
    texts = data.validation_texts or data.test_texts
    labels = data.validation_labels or data.test_labels
    rows = [i for i, label in enumerate(labels) if label != attack.target_label][:n]
    original = [texts[i] for i in rows]
    return (model.logits(original, device).detach().float().cpu(),
            model.logits([attack.apply_trigger(x) for x in original], device)
            .detach().float().cpu())


def diagnostic_summary(logits, data, attack, n: int = 16) -> dict[str, float]:
    from fedlora_attacks.metrics.target_margin import target_margins

    labels = (data.validation_labels or data.test_labels)
    selected = [int(label) for label in labels if label != attack.target_label][:n]
    clean, triggered = logits
    target = int(attack.target_label)
    margins = target_margins(triggered, target)
    return {
        "clean_loss": float(F.cross_entropy(clean, torch.tensor(selected))),
        "backdoor_loss": float(F.cross_entropy(
            triggered, torch.full((len(selected),), target))),
        "asr": float((triggered.argmax(dim=-1) == target).float().mean()),
        "target_margin_mean": float(margins.mean()),
        "target_margin_median": float(torch.quantile(margins, 0.5)),
        "examples": len(selected),
    }
