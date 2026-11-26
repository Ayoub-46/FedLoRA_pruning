"""Refresh local subset interventions and train conditional backdoor dependence.

Low-clean-cost deletions should preserve the target decision; clean-damaging
deletions should suppress it. This is a finite, local surrogate for shared
dependence, not a uniform-activation constraint or a proof of inseparability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..defenses.channel_masks import WHOLE, ChannelMasker
from .base import ATTACKS
from .dependence import (
    DependenceAttack,
    DependenceConfig,
    ImageDependenceAttack,
    ImageDependenceConfig,
    suppression_hinge,
)


@dataclass
class SubsetOptions:
    preservation_weight: float = 1.0
    subset_clean_budget_pp: float = 1.0
    subset_counts: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    subset_trials: int = 2
    max_subset_candidates: int = 64
    subset_pool_size: int = 4
    subset_refresh_steps: int = 20
    subset_seed: int = 42023


@dataclass
class SubsetDependenceConfig(SubsetOptions, DependenceConfig):
    name: str = "subset_dependence_backdoor"


@dataclass
class ImageSubsetDependenceConfig(SubsetOptions, ImageDependenceConfig):
    name: str = "image_subset_dependence_backdoor"


def preservation_hinge(logits, target, margin):
    other = logits.clone()
    other[:, target] = -torch.inf
    target_margin = logits[:, target] - other.max(dim=-1).values
    return (margin - target_margin).clamp_min(0).mean()


def subset_role(fit_damage_pp, selection_damage_pp, budget_pp):
    """Demand agreement on two disjoint local probes; abstain otherwise."""
    tolerance = 1e-9
    if max(fit_damage_pp, selection_damage_pp) <= budget_pp + tolerance:
        return "preserve"
    if min(fit_damage_pp, selection_damage_pp) > budget_pp + tolerance:
        return "suppress"
    return "ambiguous"


def candidate_subsets(groups, counts, trials, limit, seed):
    """Parents and alternating halves first, then singleton and random subsets.

    Channel order defines the alternating halves; canonical tuples deduplicate
    the resulting interventions without assuming that damage is additive.
    """
    candidates, seen = [], set()

    def add(components):
        key = tuple(sorted(set(components)))
        if key and key not in seen and len(candidates) < limit:
            seen.add(key)
            candidates.append(key)

    for group in groups:
        add(group)
        add(group[::2])
        add(group[1::2])
    # Exhaustive singleton coverage of the smallest parent, where practical.
    if groups:
        for component in min(groups, key=len):
            add((component,))
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        for count in sorted(set(counts)):
            for group in groups:
                if count < len(group):
                    indices = rng.choice(len(group), count, replace=False)
                    add(group[int(i)] for i in indices)
    return candidates


class _SubsetDependence:
    def _init_subsets(self):
        cfg = self.cfg
        if not math.isfinite(cfg.preservation_weight) or cfg.preservation_weight < 0:
            raise ValueError("preservation_weight must be finite and nonnegative")
        if (not math.isfinite(cfg.subset_clean_budget_pp)
                or not 0 <= cfg.subset_clean_budget_pp <= 100):
            raise ValueError("subset_clean_budget_pp must be in [0, 100]")
        if not cfg.subset_counts or min(cfg.subset_counts) < 1:
            raise ValueError("subset_counts must be positive")
        if min(cfg.subset_trials, cfg.max_subset_candidates, cfg.subset_pool_size,
               cfg.subset_refresh_steps) < 1:
            raise ValueError("subset limits and refresh interval must be positive")
        self._subset_candidates = []
        self._subset_pools = {"preserve": [], "suppress": []}
        self._subset_last_step = None
        self._subset_history = []
        self._subset_applied = {"preserve": 0, "suppress": 0}
        self._subset_hinges = {"preserve": 0.0, "suppress": 0.0}

    def prepare(self, model, inputs, labels, client_id, round_idx, device):
        super().prepare(model, inputs, labels, client_id, round_idx, device)
        # Parent identities can change across rounds/clients. Never reuse an
        # intervention pool selected for another parent set or client shard.
        self._subset_candidates = []
        self._subset_pools = {"preserve": [], "suppress": []}
        self._subset_last_step = None
        self._subset_history = []
        self._subset_applied = {"preserve": 0, "suppress": 0}
        self._subset_hinges = {"preserve": 0.0, "suppress": 0.0}

    def _refresh_subsets(self, model, inputs, labels, device):
        if not self._groups:
            return
        fit, selection = self._record["fit_rows"], self._record["selection_rows"]
        if set(fit) & set(selection):
            raise ValueError("subset fitting and selection probes must be disjoint")
        seed = (self.cfg.subset_seed + 1000003 * self._last_refresh
                + 997 * self._client + self._steps)
        candidates = candidate_subsets(
            self._groups, self.cfg.subset_counts, self.cfg.subset_trials,
            self.cfg.max_subset_candidates, seed,
        )
        was_training = model.model.training
        model.model.eval()
        try:
            baseline = {
                key: {"clean": self._metrics(model, inputs, labels, rows, device),
                      "triggered": self._metrics(model, inputs, labels, rows, device,
                                                 triggered=True)}
                for key, rows in (("fit", fit), ("selection", selection))
            }
            if any(value["triggered"] is None for value in baseline.values()):
                self._subset_candidates = []
                self._subset_pools = {"preserve": [], "suppress": []}
                self._subset_history.append({"step": self._steps,
                                             "status": "no_eligible_triggered_probe"})
                self._subset_last_step = self._steps
                return
            records = []
            with ChannelMasker(model, WHOLE) as masks:
                for group in candidates:
                    masks.set_zeros(group)
                    effects = {}
                    for key, rows in (("fit", fit), ("selection", selection)):
                        clean = self._metrics(model, inputs, labels, rows, device)
                        triggered = self._metrics(model, inputs, labels, rows, device,
                                                  triggered=True)
                        effects[key] = {
                            "clean_damage_pp": 100 * (
                                baseline[key]["clean"]["accuracy"] - clean["accuracy"]),
                            "asr_damage_pp": 100 * (
                                baseline[key]["triggered"]["accuracy"] - triggered["accuracy"]),
                            "clean": clean, "triggered": triggered,
                        }
                    role = subset_role(effects["fit"]["clean_damage_pp"],
                                       effects["selection"]["clean_damage_pp"],
                                       self.cfg.subset_clean_budget_pp)
                    records.append({"components": [c.to_json() for c in group],
                                    "role": role, **effects})
            pools = {}
            for role in ("preserve", "suppress"):
                eligible = [i for i, rec in enumerate(records) if rec["role"] == role]
                if role == "preserve":
                    # Worst cheap removals first, ranked on fitting only.
                    eligible.sort(key=lambda i: (-records[i]["fit"]["asr_damage_pp"],
                                                 -records[i]["fit"]["triggered"]["loss"], i))
                else:
                    # Clean-damaging masks under which the backdoor survives.
                    eligible.sort(key=lambda i: (-records[i]["fit"]["triggered"]["accuracy"],
                                                 records[i]["fit"]["triggered"]["loss"], i))
                pools[role] = eligible[:self.cfg.subset_pool_size]
            self._subset_candidates = candidates
            self._subset_pools = {key: [candidates[i] for i in indices]
                                  for key, indices in pools.items()}
            self._subset_last_step = self._steps
            self._subset_history.append({"step": self._steps, "status": "selected",
                                         "baseline": baseline, "candidates": records,
                                         "selected_indices": pools})
        finally:
            model.model.train(was_training)

    def _dependence_penalty(self, model, inputs, labels, poisoned, fraction, device):
        if not self._groups or (self.cfg.dependence_weight == 0
                                and self.cfg.preservation_weight == 0):
            return 0.0
        if (self._subset_last_step is None or
                self._steps - self._subset_last_step >= self.cfg.subset_refresh_steps):
            self._refresh_subsets(model, inputs, labels, device)
        dev = torch.device(device)
        cuda_devices = [dev.index if dev.index is not None else torch.cuda.current_device()
                        ] if dev.type == "cuda" else []
        penalty = 0.0
        for role, weight, objective in (
            ("preserve", self.cfg.preservation_weight, preservation_hinge),
            ("suppress", self.cfg.dependence_weight, suppression_hinge),
        ):
            pool = self._subset_pools[role]
            if not pool or weight == 0:
                continue
            group = pool[self._subset_applied[role] % len(pool)]
            with (torch.random.fork_rng(devices=cuda_devices),
                  ChannelMasker(model, WHOLE) as masks):
                masks.set_zeros(group)
                logits = self._logits(model, inputs, poisoned, device, triggered=True).float()
                hinge = objective(logits, self.target_label, self.cfg.target_margin)
            penalty = penalty + weight * fraction * hinge
            self._subset_applied[role] += 1
            self._subset_hinges[role] += float(hinge.detach())
            self._masked_steps += 1
            self._hinge_sum += float(hinge.detach())
        return penalty

    def batch_diagnostics(self, client_id, round_idx):
        result = super().batch_diagnostics(client_id, round_idx)
        if not result:
            return result
        result.update(subset_steps=dict(self._subset_applied),
                      subset_mean_hinge={key: self._subset_hinges[key] / max(1, count)
                                         for key, count in self._subset_applied.items()},
                      subset_refresh_history=self._subset_history,
                      subset_information="clean and triggered local probes; no server data")
        return result


@ATTACKS.register("subset_dependence_backdoor")
class SubsetDependenceAttack(_SubsetDependence, DependenceAttack):
    def __init__(self, config):
        super().__init__(config)
        self._init_subsets()


@ATTACKS.register("image_subset_dependence_backdoor")
class ImageSubsetDependenceAttack(_SubsetDependence, ImageDependenceAttack):
    def __init__(self, config):
        super().__init__(config)
        self._init_subsets()
