"""Executable errata probes for `cngpu selftest` and `cngpu fix verify`."""
from __future__ import annotations

from .base import (
    VERDICT_ABSENT,
    VERDICT_INCONCLUSIVE,
    VERDICT_PRESENT,
    VERDICT_SKIPPED,
    ProbeResult,
    collect_environment,
    get_probe,
    list_registered_probes,
    register_probe,
)

__all__ = [
    "ProbeResult",
    "VERDICT_ABSENT",
    "VERDICT_INCONCLUSIVE",
    "VERDICT_PRESENT",
    "VERDICT_SKIPPED",
    "collect_environment",
    "get_probe",
    "list_registered_probes",
    "register_probe",
]
