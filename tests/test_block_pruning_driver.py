"""Clean-only mask selection and checkpoint artifacts for block defense experiments."""

import json
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from experiments import block_pruning as driver
from fedlora_attacks.defenses.block_defenses import ANPConfig
from fedlora_attacks.defenses.ims_vit import IMSViTConfig
from test_block_defenses import population
from test_ims_native import TinyCLIP


def test_block_selection_uses_only_clean_budget():
    points = [
        {"mask_id": "none", "masked_count": 0, "clean": {"clean_accuracy": 0.9, "clean_loss": 0.5}},
        {"mask_id": "small", "masked_count": 2,
         "clean": {"clean_accuracy": 0.895, "clean_loss": 0.6}},
        {"mask_id": "large", "masked_count": 3,
         "clean": {"clean_accuracy": 0.87, "clean_loss": 0.4}},
    ]
    assert driver.select_masks(points, {"clean_accuracy": 0.9})["1"] == "small"


def test_development_population_cannot_be_the_test_split():
    data = SimpleNamespace(modality="image", info={"heldout_split": "test"})
    with pytest.raises(ValueError, match="validation images"):
        driver.approved_populations(data)


def test_final_rejects_changed_masks_before_loading_heldout_data(tmp_path, monkeypatch):
    checkpoint, masks = tmp_path / "checkpoint.pt", tmp_path / "masks.pt"
    checkpoint.write_bytes(b"checkpoint")
    masks.write_bytes(b"original")
    report = {
        "status": "development_complete", "coordinates": "clip_block",
        "checkpoint": str(checkpoint), "checkpoint_sha256": driver.sha256_file(checkpoint),
        "mask_path": str(masks), "mask_sha256": driver.sha256_file(masks),
    }
    development = tmp_path / "development.json"
    development.write_text(json.dumps(report))
    masks.write_bytes(b"changed")

    def forbidden(*args, **kwargs):
        raise AssertionError("Changed masks must be rejected before held-out reconstruction")

    monkeypatch.setattr(driver, "reconstruct", forbidden)
    with pytest.raises(ValueError, match="changed after development"):
        driver.final_evaluation(development, tmp_path / "final", "cpu")


@pytest.mark.parametrize("method", ("fp", "anp", "ims"))
def test_block_development_freezes_masks_without_triggered_evaluation(tmp_path, monkeypatch, method):
    model, fit = TinyCLIP(), population()
    before = {name: p.detach().clone() for name, p in model.model.named_parameters()}
    checkpoint = tmp_path / "source.pt"
    checkpoint.write_bytes(b"checkpoint fixture")
    cfg = OmegaConf.create({"data": {"name": "eurosat", "heldout_split": "validation"}})
    monkeypatch.setattr(driver, "source_config", lambda path: cfg)
    monkeypatch.setattr(driver, "reconstruct", lambda *args: (model, object(), object()))
    monkeypatch.setattr(driver, "approved_populations", lambda data: (fit, fit))

    def forbidden(*args, **kwargs):
        raise AssertionError("Development must not evaluate triggered or held-out data")

    monkeypatch.setattr(driver, "evaluate_image_defense", forbidden)
    report_path = driver.develop(
        checkpoint, method, tmp_path / method, "cpu", fine_tune_epochs=0,
        anp_config=ANPConfig(steps=1, batch_size=4, microbatch_size=2),
        ims_config=IMSViTConfig(init_steps=1, outer_steps=1, inner_steps=1,
                               batch_size=4, microbatch_size=2, patience=0),
    )
    report = json.loads(report_path.read_text())
    assert report["coordinates"] == "clip_block"
    assert report["fit_input_provenance"] == "clean_only"
    assert driver.sha256_file(driver.Path(report["mask_path"])) == report["mask_sha256"]
    masks = torch.load(report["mask_path"], weights_only=True)
    assert set(report["selected_masks"].values()) == set(masks)
    for name, parameter in model.model.named_parameters():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
