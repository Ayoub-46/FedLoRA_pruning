"""Optional geometry diagnostics; implementations load when probes are selected."""

from .base import PROBES, Probe, ProbeContext, ProbeResult, build_probes, run_probes

__all__ = ["PROBES", "Probe", "ProbeContext", "ProbeResult", "build_probes", "run_probes"]
