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
from fedlora_attacks.models.clip_head import CLIPZeroShotClassifier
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


@pytest.mark.parametrize("value,dtype", [(0.0, torch.bfloat16), (60000.0, torch.float16)])
def test_clip_normalization_and_scoring_stay_finite_in_low_precision(value, dtype):
    class StubCLIP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = torch.nn.Module()
            self.vision_model.embeddings = torch.nn.Module()
            self.vision_model.embeddings.patch_embedding = torch.nn.Linear(1, 1).to(dtype=dtype)
            self.text_model = torch.nn.Linear(1, 1)
            self.text_projection = torch.nn.Linear(1, 1)
            self.logit_scale = torch.nn.Parameter(torch.tensor(1.0))
            self.features = torch.nn.Parameter(torch.full((1, 2), value, dtype=dtype))

        def get_image_features(self, pixel_values):
            return self.features.expand(pixel_values.shape[0], -1)

    clip = StubCLIP()
    classifier = CLIPZeroShotClassifier(clip, torch.eye(2))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = classifier(torch.zeros(1, 3, 4, 4))
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()
    if value:
        expected = torch.full_like(logits, float(torch.exp(torch.tensor(1.0))) / 2**0.5)
        torch.testing.assert_close(logits, expected)
    logits.sum().backward()
    assert torch.isfinite(clip.features.grad).all()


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
def test_vision_neurotoxin_trains_and_reports(tmp_path):
    cfg = compose_config([
        "experiment=vision_smoke", "attack=image_neurotoxin",
        f"output_dir={tmp_path}", "fl.num_rounds=2",
        "attack.patch_size=4",
    ])
    result = run_experiment(cfg, experiment_name="test_image_neurotoxin")
    assert result.rounds == [0, 1]
    metadata = result.per_round[-1]["attack"]["per_client"]["0"]
    assert metadata["poisoned_examples"] > 0
    assert metadata["neurotoxin_mask_status"] == "applied"
