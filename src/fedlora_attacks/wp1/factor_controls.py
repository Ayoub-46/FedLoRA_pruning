"""Round-boundary controls in the repository's scaling-folded AdapterState convention.

All branches are made from the *same* already-weighted client uploads. In particular,
B refactorizes A's deployed product, rather than canonicalizing clients before averaging.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..fl.aggregation.exact_deltaw import ExactDeltaWAggregation
from ..fl.aggregation.fedit_naive import FedITNaiveAggregation
from ..fl.types import AdapterDict, AdapterState, ClientUpdate, gauge_transform


def balanced_factorization(state: AdapterState, rank: int | None = None,
                           *, scaling: float = 1.0) -> AdapterState:
    """Balanced SVD of ``state.delta_w()`` without materializing the ambient matrix.

    ``AdapterState.A`` already contains PEFT's LoRA scale. We factorize X/c and
    fold c back into A so the *optimizer's PEFT factors* are balanced. Padding
    preserves the configured adapter width at rank-deficient states. Arithmetic is done in fp64;
    the result has the input factor dtype and device.
    """
    r = state.rank if rank is None else int(rank)
    if scaling <= 0:
        raise ValueError("LoRA scaling must be positive")
    if not 1 <= r <= min(state.shape):
        raise ValueError("rank must fit the effective matrix")
    a = state.A.detach().to(device="cpu", dtype=torch.float64) / scaling
    b = state.B.detach().to(device="cpu", dtype=torch.float64)
    qa, ra = torch.linalg.qr(a, mode="reduced")
    qb, rb = torch.linalg.qr(b.T, mode="reduced")
    u, s, vh = torch.linalg.svd(ra @ rb.T, full_matrices=False)
    k = min(r, len(s))
    root = s[:k].clamp_min(0).sqrt()
    left = (qa @ u[:, :k]) * root
    right = root[:, None] * (vh[:k] @ qb.T)
    if k < r:
        left = torch.nn.functional.pad(left, (0, r - k))
        right = torch.nn.functional.pad(right, (0, 0, 0, r - k))
    return AdapterState(
        (scaling * left).to(device=state.A.device, dtype=state.A.dtype).contiguous(),
        right.to(device=state.B.device, dtype=state.B.dtype).contiguous(),
    )


def effective_error(left: AdapterDict, right: AdapterDict) -> dict[str, float]:
    if left.keys() != right.keys():
        raise ValueError("adapter layer sets differ")
    return {
        layer: float(torch.linalg.vector_norm(
            a.delta_w().double() - b.delta_w().double()
        ) / torch.linalg.vector_norm(a.delta_w().double()).clamp_min(1e-30))
        for layer, (a, b) in ((name, (left[name], right[name])) for name in left)
    }


@dataclass(frozen=True)
class WP1Branches:
    adapters: dict[str, AdapterDict]
    head: dict[str, torch.Tensor] | None
    weights: tuple[float, ...]
    relative_ab_error: dict[str, float]


def build_branches(updates: list[ClientUpdate], weights: list[float],
                   *, scaling: float = 1.0) -> WP1Branches:
    """A=factor mean; B=balanced A; C=balanced truncated product; D=full product."""
    if not updates or len(updates) != len(weights):
        raise ValueError("need matching nonempty uploads and weights")
    if any(w < 0 for w in weights) or abs(sum(weights) - 1.0) > 1e-6:
        raise ValueError("weights must be nonnegative and sum to one")
    factor = FedITNaiveAggregation().aggregate(updates, weights).next_global
    product = ExactDeltaWAggregation().aggregate(updates, weights)
    branches = {
        "A": factor,
        "B": {name: balanced_factorization(state, scaling=scaling)
              for name, state in factor.items()},
        "C": {
            name: balanced_factorization(state, factor[name].rank, scaling=scaling)
            for name, state in product.aggregate_state.items()
        },
        "D": product.aggregate_state,
    }
    head = None
    if any(u.head_state is not None for u in updates):
        if any(u.head_state is None for u in updates):
            raise ValueError("head presence differs across uploads")
        names = updates[0].head_state.keys()
        if any(u.head_state.keys() != names for u in updates):
            raise ValueError("head names differ across uploads")
        head = {
            name: sum(w * u.head_state[name] for u, w in zip(updates, weights, strict=True))
            for name in names
        }
    return WP1Branches(branches, head, tuple(float(w) for w in weights),
                       effective_error(branches["A"], branches["B"]))


def restore_uploads(snapshot: dict) -> tuple[list[ClientUpdate], list[float]]:
    """Read a server ``client_update_snapshots.pt`` round entry."""
    updates = [ClientUpdate(
        client_id=int(row["client_id"]),
        adapters={name: AdapterState(a, b) for name, (a, b) in row["adapters"].items()},
        num_examples=int(row["num_examples"]),
        head_state=row["head_state"], metadata=row.get("metadata", {}),
    ) for row in snapshot["updates"]]
    return updates, [float(w) for w in snapshot["weights"]]


def gauge_controls(adapters: AdapterDict, *, seed: int, scale: float = 2.0
                   ) -> dict[str, AdapterDict]:
    """Moderate invertible scale and orthogonal controls at fixed effective weights."""
    if not 0.25 <= scale <= 4.0:
        raise ValueError("scale must be moderate, in [0.25, 4]")
    scaled = {}
    orthogonal = {}
    for offset, (name, state) in enumerate(adapters.items()):
        eye = torch.eye(state.rank, dtype=torch.float64)
        scaled[name] = gauge_transform(state, scale * eye)
        generator = torch.Generator(device="cpu").manual_seed(seed + offset)
        random = torch.randn(state.rank, state.rank, generator=generator,
                             dtype=torch.float64)
        q, _ = torch.linalg.qr(random)
        orthogonal[name] = gauge_transform(state, q)
    return {"A_scale": scaled, "A_orthogonal": orthogonal}
