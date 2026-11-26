"""Interfaces for optional per-round geometry diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from ..fl.types import AdapterDict, AggregateResult, ClientUpdate
from ..utils.registry import Registry

INVARIANT = "invariant"
EQUIVARIANT = "equivariant"
GAUGE_VARIANT = "gauge_variant"

ProbeCategory = Literal["invariant", "equivariant", "gauge_variant"]
PROBE_CATEGORIES = (INVARIANT, EQUIVARIANT, GAUGE_VARIANT)


@dataclass
class ProbeContext:
    """Everything a probe may need for one round — all dW-derivable."""

    client_updates: list[ClientUpdate]
    aggregate: AggregateResult
    round_idx: int
    prev_aggregate: AggregateResult | None = None
    prev_client_updates: list[ClientUpdate] | None = None
    """Last round's client updates, matched by ``client_id``. Needed by the alignment
    probe's round-to-round (client_i^t vs client_i^{t-1}) pairing — the one signed
    quantity that requires the previous round's raw per-client factors, which are not
    reconstructable from stored logs. None on the first round."""
    weights: list[float] | None = None
    """The weights q_i the round actually aggregated under (defence output, or p_i).

    Positionally aligned with ``client_updates``. A probe that reconstructs an aggregate
    MUST use these rather than recomputing FedAvg weights from ``num_examples``, or
    under a reweighting defence it would report the spectrum of an aggregate the server
    never formed. None means "the protocol weights p_i".
    """
    coalition_ids: tuple[int, ...] = ()
    """Which clients count as the coalition, for probes that measure a K/H partition.

    Supplied rather than inferred from ``metadata["malicious"]`` because the partition is
    a MEASUREMENT parameter, not an attack one: E-A3's lever check wants the same split
    in the benign arm, where no client is malicious and the metadata would be empty.
    Empty tuple means "no partition" and the partitioned statistics are skipped.
    """
    canonical_frames: AdapterDict | None = None
    """Rank-r SVD-truncated frame of the EXACT aggregate, per layer.

    A gauge-canonical reference frame, computed when requested independently of which
    aggregation strategy is in force. Probes that need a reference (angles, det-sign)
    report against both this and the in-force consensus, so a canonical-gauge reading
    of the benign null needs no re-run. None when the server did not compute it.
    """

    @property
    def consensus(self):
        """The redistributed global adapters (the consensus frame this round)."""
        return self.aggregate.next_global


@dataclass
class ProbeResult:
    name: str
    category: ProbeCategory
    values: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.category not in PROBE_CATEGORIES:
            raise ValueError(
                f"probe '{self.name}': category must be one of {PROBE_CATEGORIES}, "
                f"got {self.category!r}"
            )

    @property
    def invariant(self) -> bool:
        """True only for the ``invariant`` category.

        Deliberately NOT the negation of "gauge_variant": an equivariant probe is not
        invariant either, and treating the split as binary is what the third category
        exists to prevent.
        """
        return self.category == INVARIANT


@runtime_checkable
class Probe(Protocol):
    name: str
    category: ProbeCategory

    def __call__(self, ctx: ProbeContext) -> ProbeResult: ...


PROBES: Registry[type[Probe]] = Registry("probe")


def build_probes(names: list[str]) -> list[Probe]:
    if names:
        from importlib import import_module

        import_module(".probes", __package__)
    return [PROBES.get(n)() for n in names]


def run_probes(ctx: ProbeContext, probes: list[Probe]) -> dict[str, ProbeResult]:
    return {p.name: p(ctx) for p in probes}
