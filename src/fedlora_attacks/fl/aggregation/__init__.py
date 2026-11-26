"""Pluggable aggregation strategies (registered on import)."""

from .base import (
    AGGREGATIONS,
    Aggregation,
    active_clients,
    build_aggregation,
    canonical_frames,
    deltaw_discrepancy,
    normalized_weights,
    resolve_weights,
)
from .exact_deltaw import ExactDeltaWAggregation, rank_r_factorization
from .fedit_naive import FedITNaiveAggregation

__all__ = [
    "Aggregation",
    "AGGREGATIONS",
    "build_aggregation",
    "canonical_frames",
    "deltaw_discrepancy",
    "normalized_weights",
    "resolve_weights",
    "active_clients",
    "FedITNaiveAggregation",
    "ExactDeltaWAggregation",
    "CanonicalizedFedITAggregation",
    "canonicalize",
    "ConsensusFrameAggregation",
    "MagnitudeConsensusFrameAggregation",
    "estimate_frame",
    "FRAME_ESTIMATORS",
    "COORDINATE_RULES",
    "CoordinateAggregation",
    "WeightedMeanCoordinates",
    "CoordinateMedian",
    "TrimmedMeanCoordinates",
    "GeometricMedianCoordinates",
    "build_coordinate_aggregation",
    "project_coordinates",
    "rank_r_factorization",
]


_OPTIONAL_EXPORTS = {
    "CanonicalizedFedITAggregation": "canonicalized_fedit",
    "canonicalize": "canonicalized_fedit",
    "COORDINATE_RULES": "consensus_frame",
    "FRAME_ESTIMATORS": "consensus_frame",
    "ConsensusFrameAggregation": "consensus_frame",
    "CoordinateAggregation": "consensus_frame",
    "CoordinateMedian": "consensus_frame",
    "GeometricMedianCoordinates": "consensus_frame",
    "MagnitudeConsensusFrameAggregation": "consensus_frame",
    "TrimmedMeanCoordinates": "consensus_frame",
    "WeightedMeanCoordinates": "consensus_frame",
    "build_coordinate_aggregation": "consensus_frame",
    "estimate_frame": "consensus_frame",
    "project_coordinates": "consensus_frame",
}


def __getattr__(name):
    if name not in _OPTIONAL_EXPORTS:
        raise AttributeError(name)
    from importlib import import_module

    value = getattr(import_module("." + _OPTIONAL_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
