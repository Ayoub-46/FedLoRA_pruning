"""Offline checks for the image path used by EuroSAT experiments."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from fedlora_attacks.attacks.image_patch_backdoor import ImagePatchBackdoorAttack, ImagePatchConfig
from fedlora_attacks.config_compose import compose_config
from fedlora_attacks.data import base as data_base
from fedlora_attacks.data.eurosat import EUROSAT_CLASSES, EuroSATSplits, PixelView
from fedlora_attacks.metrics.classification import backdoor_image_metrics
from fedlora_attacks.runner import run_experiment


def test_federated_loader_passes_requested_eurosat_split(monkeypatch):
    seen = []

    def fake_loader(num_train, num_test, seed, *, heldout_split):
        seen.append(heldout_split)
        pixels = np.zeros((48, 3, 32, 32), dtype=np.float16)
        view = PixelView(pixels, np.arange(48))
        return EuroSATSplits(
            view, [i % 2 for i in range(48)], view, [i % 2 for i in range(48)],
            EUROSAT_CLASSES, heldout_split=heldout_split,
        )

    monkeypatch.setattr(data_base, "load_eurosat", fake_loader)
    fed = data_base.build_federated_data(
        "eurosat", 48, 48, num_clients=2, alpha=float("inf"), seed=0,
        heldout_split="validation",
    )
    assert seen == ["validation"]
    assert fed.data.info["heldout_split"] == "validation"


def test_image_patch_replacement_and_heldout_asr():
    pixels = np.zeros((4, 3, 8, 8), dtype=np.float16)
    pixels[:2, 0] = 1
    pixels[2:, 1] = 1
    images = PixelView(pixels, np.arange(4))
    labels = [0, 0, 1, 1]
    attack = ImagePatchBackdoorAttack(ImagePatchConfig(
        malicious_client_ids=(0,), poison_fraction=1.0, patch_size=2,
    ))
    rng = np.random.default_rng(5)
    baseline_rng = copy.deepcopy(rng)
    poisoned, poisoned_labels = attack.poison_images(images, labels, 0, 0, rng)
    assert len(poisoned) == len(images)
    assert poisoned_labels == [0, 0, 0, 0]
    assert np.array_equal(rng.integers(100, size=5), baseline_rng.integers(100, size=5))
    assert np.all(poisoned.take([2, 3])[..., -2:, -2:] == 2)
    assert np.array_equal(images.take([2, 3]), pixels[2:])

    class Model:
        model = torch.nn.Linear(1, 1)

        def image_logits(self, values, device):
            values = torch.as_tensor(values).float()
            # A patched pixel makes the target class win; clean rows keep their label.
            patch = values[..., -2:, -2:].mean(dim=(1, 2, 3))
            return torch.stack((values[:, 0].mean(dim=(1, 2)) + patch,
                                values[:, 1].mean(dim=(1, 2))), dim=-1)

    metrics = backdoor_image_metrics(Model(), images, labels, 2, attack, batch_size=2)
    assert metrics["clean_accuracy"] == 1
    assert metrics["asr"] == 1
    assert metrics["triggered_count"] == 2


@pytest.mark.smoke
def test_vision_federated_round_and_checkpoint(tmp_path):
    cfg = compose_config([
        "experiment=vision_smoke", f"output_dir={tmp_path}",
        "persist_global_at_rounds=[0]",
    ])
    result = run_experiment(cfg, experiment_name="test_vision")
    assert len(result.per_round) == 1
    assert result.final_asr is not None
    assert result.per_round[0]["asr"] is not None
    summary = json.loads((Path(result.run_dir) / "summary.json").read_text())
    assert summary["modality"] == "image"
    assert summary["evaluation_split"] == "test"
    checkpoint = Path(result.run_dir) / "checkpoints" / "global_round_0000.pt"
    assert checkpoint.is_file()
    continued = copy.deepcopy(cfg)
    continued.initial_checkpoint = str(checkpoint)
    continued.persist_global_at_rounds = []
    continued.attack.attack_stop_round = 1
    resumed = run_experiment(continued, experiment_name="test_vision_resume")
    assert resumed.rounds == [1]


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("attack_name", "rounds", "diagnostic"),
    [
        ("image_neurotoxin", 2, "neurotoxin_mask_status"),
        ("image_mimicry_backdoor", 1, "mimicry_effective_norm_ratio"),
    ],
)
def test_vision_attack_variants_train_and_report(tmp_path, attack_name, rounds, diagnostic):
    cfg = compose_config([
        "experiment=vision_smoke", f"attack={attack_name}",
        f"output_dir={tmp_path}", f"fl.num_rounds={rounds}",
        "attack.patch_size=4",
    ])
    result = run_experiment(cfg, experiment_name=f"test_{attack_name}")
    assert result.rounds == list(range(rounds))
    metadata = result.per_round[-1]["attack"]["per_client"]["0"]
    assert metadata["poisoned_examples"] > 0
    assert diagnostic in metadata
    if attack_name == "image_neurotoxin":
        assert metadata[diagnostic] == "applied"
