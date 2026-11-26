"""Federated-learning simulation: domain types, aggregation, client/server loop."""

# Export leaf types and aggregation only; client/server imports would create a cycle.
from .aggregation import (
    AGGREGATIONS,
    Aggregation,
    build_aggregation,
    deltaw_discrepancy,
)
from .types import (
    AdapterDict,
    AdapterState,
    AggregateResult,
    ClientUpdate,
    GlobalState,
)

__all__ = [
    "AdapterState",
    "AdapterDict",
    "ClientUpdate",
    "GlobalState",
    "AggregateResult",
    "Aggregation",
    "AGGREGATIONS",
    "build_aggregation",
    "deltaw_discrepancy",
]
