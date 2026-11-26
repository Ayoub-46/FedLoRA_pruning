"""Check the clean-saliency projection in both client training paths."""

import pytest
import torch

from fedlora_attacks.attacks.saliency_necessity import _SaliencyNecessity
from fedlora_attacks.config_compose import compose_config
from fedlora_attacks.runner import build_attack_from_cfg, run_experiment


@pytest.mark.parametrize(
    ("attack_name", "experiment"),
    [
        ("saliency_necessity_backdoor", "quickstart"),
        ("image_saliency_necessity_backdoor", "vision_smoke"),
    ],
)
def test_saliency_necessity_trains_with_selected_coordinates(
    tmp_path, monkeypatch, attack_name, experiment,
):
    original = _SaliencyNecessity.projected_batch
    inspected = []

    def audit_projection(self, model, *args):
        result = original(self, model, *args)
        named = {id(parameter): name for name, parameter in model.model.named_parameters()}
        for parameter_id, mask in result[2].items():
            name = named[parameter_id]
            assert mask.dtype == torch.bool and bool(mask.any())
            if "lora_B" in name:
                assert torch.equal(mask, mask[:, :1].expand_as(mask))
            else:
                assert "classifier" in name
                assert torch.equal(mask, mask[:1, :].expand_as(mask))
            inspected.append(name)
        return result

    monkeypatch.setattr(_SaliencyNecessity, "projected_batch", audit_projection)
    cfg = compose_config([
        f"experiment={experiment}", f"attack={attack_name}",
        f"output_dir={tmp_path}", "fl.num_rounds=1", "fl.local_steps=4",
        "attack.fit_size=8", "attack.selection_size=8",
        "attack.salient_count=4", "attack.screen_count=8",
        "attack.refresh_rounds=1",
    ])
    if experiment == "vision_smoke":
        cfg.attack.patch_size = 4
    result = run_experiment(cfg, experiment_name=f"test_{attack_name}")
    metadata = result.per_round[0]["attack"]["per_client"]["0"]
    assert metadata["active"] is True
    assert 0 < metadata["saliency_necessity_selected_count"] <= 4
    assert metadata["saliency_necessity_backdoor_steps"] > 0
    assert metadata["saliency_necessity_fit_count"] == 8
    assert metadata["saliency_necessity_selection_count"] == 8
    assert metadata["saliency_necessity_screened_count"] == 8
    assert metadata["saliency_necessity_positive_hard_ablation_count"] >= 1
    assert metadata["saliency_necessity_selected_individual_clean_loss_damage_sum"] > 0
    assert len(metadata["saliency_necessity_selected_components"]) == metadata[
        "saliency_necessity_selected_count"
    ]
    assert metadata["saliency_necessity_hard_clean_loss_damage"] is not None
    assert inspected and all("lora_A" not in name for name in inspected)


def test_saliency_necessity_requires_replacement_pairing():
    cfg = compose_config(["attack=saliency_necessity_backdoor"])
    cfg.attack.poison_mode = "append"
    with pytest.raises(ValueError, match="replace"):
        build_attack_from_cfg(cfg.attack)


def test_saliency_necessity_rejects_smaller_screen_than_selection():
    cfg = compose_config(["attack=saliency_necessity_backdoor"])
    cfg.attack.screen_count = 1
    with pytest.raises(ValueError, match="screen_count"):
        build_attack_from_cfg(cfg.attack)
