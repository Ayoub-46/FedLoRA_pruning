"""Shared reconstruction helpers for checkpoint pruning experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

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
        from fedlora_attacks.models.clip_head import clip_prompt_templates, zeroshot_prompt_names
        extras["class_names"] = zeroshot_prompt_names(fed.data.label_names, str(cfg.data.name))
        extras["prompt_templates"] = clip_prompt_templates(str(cfg.data.name))
    model = build_lora_model(spec, tokenizer, fed.data.num_labels,
                             max_length=int(cfg.model.get("max_length", 32)),
                             **extras).to(device)
    return model, fed.data, attack
