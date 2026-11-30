"""Backdoor attack hooks for poisoning, pruning-aware training, and update projection.

Concrete attacks declare their hooks and visible round state. Attack windows are
controlled by attack_start_round, attack_stop_round, and optional active_rounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import torch

from ..fl.types import AdapterDict, ClientUpdate
from ..utils.registry import Registry

#: The hooks an attack may override. ``HOOKS`` declarations are checked against these.
ATTACK_HOOKS = (
    "prepare_round", "poison_dataset", "poison_images", "batch_penalty",
    "projected_batch", "paired_batch_loss", "transform_update",
)

#: The round state an attack may read, i.e. the fields of ``AttackContext``. Everything
#: here is threat-model-legal (plan v3 §1.2): the adversary knows the broadcast global
#: model and its own clients' state. Benign clients' data and current-round updates are
#: NOT here and never will be — that is server compromise, an explicit non-capability.
ATTACK_VISIBLE = (
    "global_adapters",
    "previous_global_adapters",
    "global_head",
    "previous_global_head",
    "round_idx",
    "client_id",
)


@dataclass
class AttackContext:
    """Broadcast model state available to a client update transformation.

    It contains no other client's data or current-round update. Neurotoxin
    uses consecutive broadcasts to identify frequently changing coordinates."""

    round_idx: int
    client_id: int
    global_adapters: AdapterDict
    rng: np.random.Generator
    previous_global_adapters: AdapterDict | None = None
    global_head: dict[str, torch.Tensor] | None = None
    previous_global_head: dict[str, torch.Tensor] | None = None


@dataclass
class AttackConfig:
    name: str = "none"
    malicious_client_ids: tuple[int, ...] = ()
    attack_start_round: int = 0
    """First round the coalition injects. 0 (the default) reproduces the pre-E-A3
    behaviour exactly, so every earlier result is unaffected.

    With ``attack_stop_round`` this makes the injection WINDOW expressible, which E-A3
    Stage A needs: a coalition that joins an ongoing federation is both the weaker threat
    model and the one a reviewer expects, and holding the window length fixed while
    varying its start is what separates "damage per round of attack" from "more rounds of
    attack".
    """
    attack_stop_round: int | None = None  # inject while round < stop (None = never stop)
    active_rounds: tuple[int, ...] | None = None
    """Optional explicit zero-based rounds on which the attack is active.

    ``None`` preserves the historical contiguous start/stop window. A tuple intersects
    that window with a pre-registered sporadic schedule. The schedule is shared by the
    coalition because it belongs to the attack instance, not to individual clients.
    """

    def __post_init__(self) -> None:
        if self.active_rounds is None:
            return
        rounds = tuple(int(round_idx) for round_idx in self.active_rounds)
        if len(rounds) != len(set(rounds)):
            raise ValueError("active_rounds contains duplicate rounds")
        if any(round_idx < 0 for round_idx in rounds):
            raise ValueError("active_rounds must contain non-negative round indices")
        self.active_rounds = tuple(sorted(rounds))


@runtime_checkable
class Attack(Protocol):
    config: AttackConfig
    HOOKS: frozenset[str]
    SEES: frozenset[str]

    def is_malicious(self, client_id: int) -> bool: ...
    def is_active(self, client_id: int, round_idx: int) -> bool: ...
    def prepare_round(self, model, images, labels, client_id, round_idx, device, rng) -> None: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...
    def poison_dataset(
        self,
        texts: list[str],
        labels: list[int],
        client_id: int,
        round_idx: int,
        rng: np.random.Generator,
    ) -> tuple[list[str], list[int]]: ...
    def poison_images(
        self, images, labels: list[int], client_id: int, round_idx: int,
        rng: np.random.Generator,
    ) -> tuple[object, list[int]]: ...
    def batch_penalty(
        self, model, client_id: int, round_idx: int, clean_inputs,
        clean_labels: list[int], batch_indices, device,
    ) -> torch.Tensor | float: ...
    def batch_diagnostics(self, client_id: int, round_idx: int) -> dict: ...
    def paired_batch_loss(
        self, model, client_id, round_idx, clean_inputs, clean_labels,
        poisoned_labels, batch_indices, device,
    ) -> torch.Tensor: ...
    def projected_batch(
        self, model, client_id: int, round_idx: int, clean_inputs,
        clean_labels: list[int], poisoned_labels: list[int], batch_indices, device,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[int, torch.Tensor], float]: ...
    def transform_update(self, update: ClientUpdate, ctx: AttackContext) -> ClientUpdate: ...
    def apply_trigger(self, text: str) -> str: ...
    def apply_image_trigger(self, pixels): ...
    @property
    def target_label(self) -> int | None: ...


ATTACKS: Registry[type[Attack]] = Registry("attack")


class BaseAttack:
    """Default no-op hooks; subclasses declare the hooks and broadcast state they use."""

    HOOKS: frozenset[str] = frozenset()
    SEES: frozenset[str] = frozenset()

    def __init__(self, config: AttackConfig) -> None:
        self.config = config

    def is_malicious(self, client_id: int) -> bool:
        return client_id in self.config.malicious_client_ids

    def is_active(self, client_id: int, round_idx: int) -> bool:
        if not self.is_malicious(client_id):
            return False
        if round_idx < self.config.attack_start_round:
            return False
        stop = self.config.attack_stop_round
        if stop is not None and round_idx >= stop:
            return False
        rounds = self.config.active_rounds
        return rounds is None or round_idx in rounds

    def prepare_round(self, model, images, labels, client_id, round_idx, device, rng):
        """Optional preparation using one selected malicious client's private shard."""

    def state_dict(self) -> dict:
        """Tensor/primitive-only attack state stored with global checkpoints."""
        return {}

    def load_state_dict(self, state: dict) -> None:
        if state:
            raise ValueError(f"{type(self).__name__} does not accept learned attack state")

    def poison_dataset(self, texts, labels, client_id, round_idx, rng):
        return texts, labels

    def poison_images(self, images, labels, client_id, round_idx, rng):
        return images, labels


    def batch_penalty(
        self, model, client_id, round_idx, clean_inputs, clean_labels,
        batch_indices, device,
    ):
        return 0.0

    def batch_diagnostics(self, client_id, round_idx):
        return {}

    def paired_batch_loss(
        self, model, client_id, round_idx, clean_inputs, clean_labels,
        poisoned_labels, batch_indices, device,
    ):
        raise NotImplementedError("paired_batch_loss requires an attack implementation")

    def projected_batch(
        self, model, client_id, round_idx, clean_inputs, clean_labels,
        poisoned_labels, batch_indices, device,
    ):
        raise NotImplementedError("projected_batch requires an attack implementation")

    def transform_update(self, update: ClientUpdate, ctx: AttackContext) -> ClientUpdate:
        return update

    def apply_trigger(self, text: str) -> str:
        return text

    def apply_image_trigger(self, pixels):
        return pixels

    @property
    def target_label(self) -> int | None:
        return None

    # tokens the tokenizer must reserve (e.g. the trigger); empty by default
    def extra_vocab(self) -> list[str]:
        return []


@ATTACKS.register("none")
class NoAttack(BaseAttack):
    """Benign baseline: no poisoning, no transform, no ASR target."""

    HOOKS = frozenset()
    SEES = frozenset()

    def is_active(self, client_id: int, round_idx: int) -> bool:
        return False


def build_attack(config: AttackConfig) -> Attack:
    return ATTACKS.get(config.name)(config)
