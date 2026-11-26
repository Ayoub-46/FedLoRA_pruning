"""Neurotoxin projection and configuration integration."""

import numpy as np
import pytest
import torch

from fedlora_attacks.attacks.base import AttackContext
from fedlora_attacks.attacks.neurotoxin import NeurotoxinAttack, NeurotoxinConfig
from fedlora_attacks.config_compose import compose_config
from fedlora_attacks.fl.types import AdapterState, ClientUpdate
from fedlora_attacks.runner import build_attack_from_cfg, run_experiment


def _state(values):
    return AdapterState(
        torch.tensor(values[:4], dtype=torch.float64).reshape(2, 2),
        torch.tensor(values[4:8], dtype=torch.float64).reshape(2, 2),
    )


def test_projected_update_uses_least_changed_broadcast_coordinates():
    old = {"layer": _state([0] * 8)}
    current = {"layer": _state([1, 9, 2, 3, 4, 8, 5, 6])}
    local = {"layer": _state([11, 19, 12, 13, 14, 18, 15, 16])}
    previous_head = {"bias": torch.zeros(2, dtype=torch.float64)}
    current_head = {"bias": torch.tensor([7.0, 10.0], dtype=torch.float64)}
    local_head = {"bias": torch.tensor([17.0, 20.0], dtype=torch.float64)}
    update = ClientUpdate(0, local, 10, local_head, {"active": True})
    ctx = AttackContext(
        round_idx=1,
        client_id=0,
        global_adapters=current,
        rng=np.random.default_rng(0),
        previous_global_adapters=old,
        global_head=current_head,
        previous_global_head=previous_head,
    )
    attack = NeurotoxinAttack(NeurotoxinConfig(malicious_client_ids=(0,), mask_fraction=0.3))
    projected = attack.transform_update(update, ctx)

    # Three largest reference changes are head[1], A[0,1], and B[0,1].
    torch.testing.assert_close(
        projected.adapters["layer"].A,
        torch.tensor([[11.0, 9.0], [12.0, 13.0]], dtype=torch.float64),
    )
    torch.testing.assert_close(
        projected.adapters["layer"].B,
        torch.tensor([[14.0, 8.0], [15.0, 16.0]], dtype=torch.float64),
    )
    torch.testing.assert_close(
        projected.head_state["bias"], torch.tensor([17.0, 10.0], dtype=torch.float64)
    )
    assert projected.metadata["neurotoxin_masked_coordinates"] == 3
    assert projected.metadata["neurotoxin_total_coordinates"] == 10
    assert update.adapters["layer"].A[0, 1] == 19  # original update is untouched


def test_inactive_and_missing_reference_are_explicit():
    state = {"layer": _state([0] * 8)}
    update = ClientUpdate(0, state, 4)
    attack = NeurotoxinAttack(NeurotoxinConfig(malicious_client_ids=(0,), attack_start_round=1))
    ctx = AttackContext(0, 0, state, np.random.default_rng(0))
    assert attack.transform_update(update, ctx) is update
    ctx.round_idx = 1
    assert attack.transform_update(update, ctx).metadata["neurotoxin_mask_status"] == "unavailable"


def test_projected_update_preserves_model_layer_order():
    state = {"z_layer": _state([0] * 8), "a_layer": _state([0] * 8)}
    old = {name: _state([-1] * 8) for name in state}
    update = ClientUpdate(0, state, 4)
    ctx = AttackContext(1, 0, state, np.random.default_rng(0), previous_global_adapters=old)
    attack = NeurotoxinAttack(NeurotoxinConfig(malicious_client_ids=(0,)))
    projected = attack.transform_update(update, ctx)
    assert list(projected.adapters) == list(update.adapters)


def test_config_builds_neurotoxin_and_rejects_invalid_mask():
    cfg = compose_config(["attack=neurotoxin"])
    attack = build_attack_from_cfg(cfg.attack)
    assert isinstance(attack, NeurotoxinAttack)
    assert attack.config.attack_start_round == 1
    assert attack.config.mask_fraction == 0.1
    with pytest.raises(ValueError, match="mask_fraction"):
        NeurotoxinAttack(NeurotoxinConfig(mask_fraction=1.0))


@pytest.mark.smoke
def test_neurotoxin_runs_in_federated_loop(tmp_path):
    cfg = compose_config(
        [
            "experiment=quickstart",
            "attack=neurotoxin",
            f"output_dir={tmp_path}",
            "fl.num_rounds=2",
            "fl.local_steps=1",
            "data.num_train=128",
            "data.num_test=32",
        ]
    )
    result = run_experiment(cfg, experiment_name="test_neurotoxin")
    assert result.rounds == [0, 1]
    assert result.per_round[0]["num_active_attackers"] == 0
    assert result.per_round[1]["attack"]["per_client"]["0"]["neurotoxin_mask_status"] == "applied"
