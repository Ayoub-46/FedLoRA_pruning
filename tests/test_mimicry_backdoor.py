"""Clean-shadow mimicry uses own data and effective LoRA geometry."""

from __future__ import annotations

import math

import numpy as np
import torch

from fedlora_attacks.attacks.base import CleanUpdateReference
from fedlora_attacks.attacks.mimicry_backdoor import MimicryBackdoorAttack, MimicryConfig
from fedlora_attacks.config_compose import compose_config
from fedlora_attacks.fl.client import ClientConfig, LoRAClient
from fedlora_attacks.fl.types import AdapterState
from fedlora_attacks.runner import build_attack_from_cfg


def _state(a: float, b: tuple[float, float]) -> AdapterState:
    return AdapterState(torch.tensor([[a]]), torch.tensor([b]))


class _LiveModel:
    def __init__(self, a: float, b: tuple[float, float]):
        self.a = torch.nn.Parameter(torch.tensor([[a]]))
        self.b = torch.nn.Parameter(torch.tensor([b]))

    def live_adapters(self):
        return {"layer": (self.a, self.b)}

    def live_head_state(self):
        return {}


def test_mimicry_penalty_tracks_effective_norm_and_angle_with_gradients():
    broadcast = {"layer": _state(0.0, (1.0, 0.0))}
    clean = {"layer": _state(1.0, (1.0, 0.0))}
    reference = CleanUpdateReference(broadcast, clean, {}, {})
    attack = MimicryBackdoorAttack(MimicryConfig(malicious_client_ids=(0,)))

    matching = _LiveModel(1.0, (1.0, 0.0))
    assert float(attack.loss_penalty(matching, 0, 0, reference)) == 0.0

    rotated = _LiveModel(1.0, (0.0, 1.0))
    penalty = attack.loss_penalty(rotated, 0, 0, reference)
    assert float(penalty) > 0
    penalty.backward()
    assert rotated.b.grad is not None and torch.isfinite(rotated.b.grad).all()
    assert float(rotated.b.grad.abs().sum()) > 0

    oversized = _LiveModel(2.0, (1.0, 0.0))
    assert float(attack.loss_penalty(oversized, 0, 0, reference)) > 0
    gauge_equivalent = _LiveModel(0.5, (2.0, 0.0))
    assert math.isclose(float(attack.loss_penalty(gauge_equivalent, 0, 0, reference)), 0.0)
    assert attack.loss_penalty(rotated, 1, 0, None) == 0.0

    # At the broadcast, the effective displacement is zero. The penalty must
    # still send a finite gradient toward the clean shadow on the first step.
    initial = _LiveModel(0.0, (1.0, 0.0))
    first_step = attack.loss_penalty(initial, 0, 0, reference)
    first_step.backward()
    assert torch.isfinite(initial.a.grad).all()
    assert float(initial.a.grad.abs().sum()) > 0


def test_mimicry_head_penalty_backpropagates():
    class HeadModel(_LiveModel):
        def __init__(self):
            super().__init__(1.0, (1.0, 0.0))
            self.head = torch.nn.Parameter(torch.tensor([3.0]))

        def live_head_state(self):
            return {"head": self.head}

    reference = CleanUpdateReference(
        {"layer": _state(0.0, (1.0, 0.0))},
        {"layer": _state(1.0, (1.0, 0.0))},
        {"head": torch.tensor([0.0])},
        {"head": torch.tensor([1.0])},
    )
    model = HeadModel()
    attack = MimicryBackdoorAttack(MimicryConfig(malicious_client_ids=(0,)))
    attack.loss_penalty(model, 0, 0, reference).backward()
    assert model.head.grad is not None and float(model.head.grad.abs().sum()) > 0


def test_clean_shadow_uses_own_unpoisoned_data_and_restores_broadcast(monkeypatch):
    class FakeModel:
        def __init__(self):
            self.state = _state(0.0, (1.0, 0.0))

        def set_adapters(self, adapters):
            self.state = adapters["layer"].clone()

        def get_adapters(self):
            return {"layer": self.state.clone()}

        def set_head_state(self, head):
            pass

        def get_head_state(self):
            return {}

    attack = MimicryBackdoorAttack(
        MimicryConfig(
            malicious_client_ids=(0,),
            trigger="cf",
            target_label=0,
            poison_fraction=1.0,
            poison_mode="replace",
        )
    )
    client = LoRAClient(0, ["news a", "news b"], [1, 2], attack, ClientConfig())
    model = FakeModel()
    calls = []

    def fake_train(
        model, texts, labels, round_idx, device, rng, reference=None, apply_attack_penalty=True
    ):
        calls.append(
            (list(texts), list(labels), reference, apply_attack_penalty, float(model.state.A[0, 0]))
        )
        model.state = (
            _state(1.0, (1.0, 0.0)) if not apply_attack_penalty else _state(1.0, (0.5, 0.5))
        )

    monkeypatch.setattr(client, "_train", fake_train)
    update = client.local_train(
        model,
        {"layer": _state(0.0, (1.0, 0.0))},
        0,
        rng=np.random.default_rng(9),
        global_head={},
    )
    shadow, poisoned = calls
    assert shadow[0:2] == (["news a", "news b"], [1, 2])
    assert shadow[2] is None and not shadow[3] and shadow[4] == 0.0
    assert all(text.startswith("cf ") for text in poisoned[0])
    assert poisoned[1] == [0, 0]
    assert poisoned[2] is not None and poisoned[3] and poisoned[4] == 0.0
    assert update.metadata["mimicry_effective_norm_ratio"] > 0
    assert update.metadata["active"]


def test_mimicry_config_composes_and_registers():
    cfg = compose_config(
        [
            "attack=mimicry_backdoor",
            "attack.attack_start_round=30",
            "attack.attack_stop_round=50",
            "attack.active_rounds=[30,32,36,41]",
        ]
    )
    attack = build_attack_from_cfg(cfg.attack)
    assert isinstance(attack, MimicryBackdoorAttack)
    assert attack.cfg.trigger == "cf"
    assert [attack.is_active(0, round_idx) for round_idx in (29, 30, 31, 32, 50)] == [
        False,
        True,
        False,
        True,
        False,
    ]
