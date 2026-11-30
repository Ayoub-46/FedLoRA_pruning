"""Exercise the batch-aware attacker through the real client and FL loop."""

import pytest

from fedlora_attacks.config_compose import compose_config
from fedlora_attacks.defenses.trigger_aware import TriggerAwarePruner
from fedlora_attacks.runner import build_attack_from_cfg, run_experiment


@pytest.mark.parametrize(
    ("attack_name", "experiment"),
    [
        ("shared_necessity_backdoor", "quickstart"),
        ("image_shared_necessity_backdoor", "vision_smoke"),
    ],
)
def test_shared_necessity_search_uses_client_batch_and_reports_mask(
    tmp_path, attack_name, experiment,
):
    cfg = compose_config([
        f"experiment={experiment}", f"attack={attack_name}",
        f"output_dir={tmp_path}", "fl.num_rounds=1", "fl.local_steps=1",
        "attack.fit_size=4", "attack.selection_size=8",
        "attack.probe_batch_size=4", "attack.clean_budget_pp=100",
        "attack.robust_start_asr=0",
        "attack.mask_counts=[1,2]", "attack.clean_penalties=[0.0]",
        "attack.mask_scopes=[adapter_only,head_only]",
    ])
    if experiment == "vision_smoke":
        cfg.attack.patch_size = 4
    result = run_experiment(cfg, experiment_name=f"test_{attack_name}")
    metadata = result.per_round[0]["attack"]["per_client"]["0"]
    assert metadata["active"] is True
    assert metadata["shared_necessity_status"] == "selected"
    assert metadata["shared_necessity_candidate_count"] > 0
    assert metadata["shared_necessity_feasible_count"] > 0
    assert metadata["shared_necessity_selected_count"] > 0
    assert metadata["shared_necessity_masked_loss_steps"] > 0
    assert metadata["shared_necessity_selected_scope"] in (
        "intact", "adapter_only", "head_only",
    )


def test_shared_necessity_config_rejects_invalid_weight():
    cfg = compose_config(["attack=shared_necessity_backdoor"])
    cfg.attack.robust_weight = -1
    with pytest.raises(ValueError, match="robust_weight"):
        build_attack_from_cfg(cfg.attack)


def test_shared_necessity_warmup_defers_masked_loss(tmp_path, monkeypatch):
    monkeypatch.setattr(
        TriggerAwarePruner, "evaluate",
        lambda *_args, **_kwargs: (0.5, 0.0, 1.0),
    )
    cfg = compose_config([
        "experiment=vision_smoke", "attack=image_shared_necessity_backdoor",
        f"output_dir={tmp_path}", "fl.num_rounds=1", "fl.local_steps=1",
        "attack.patch_size=4", "attack.robust_start_asr=1.0",
        "attack.fit_size=4", "attack.selection_size=8",
    ])
    result = run_experiment(cfg, experiment_name="test_shared_necessity_warmup")
    metadata = result.per_round[0]["attack"]["per_client"]["0"]
    assert metadata["shared_necessity_status"] == "warmup"
    assert metadata["shared_necessity_candidate_count"] == 0
    assert metadata["shared_necessity_masked_loss_steps"] == 0
