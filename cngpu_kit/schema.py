"""Standardized Agent-Native JSON response envelope and exit codes."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any

from . import __version__

SCHEMA_VERSION = "cngpu-kit/v1"

# Semantic exit codes so agents can branch without regex-parsing stdout.
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_ENV_FAIL = 2
EXIT_PARITY_OR_CHECK_FAIL = 3
EXIT_CHECK_FAIL = EXIT_PARITY_OR_CHECK_FAIL
EXIT_ABI_HAZARD = 4
EXIT_TIMEOUT = 124


def truncate_text(text: str, max_chars: int = 2400, tail_only: bool = True) -> str:
    """Keep stdout/stderr snippets bounded so agent context windows never blow up."""
    if len(text) <= max_chars:
        return text
    if tail_only:
        return f"... [truncated {len(text) - max_chars} chars] ...\n" + text[-max_chars:]
    half = max_chars // 2
    return text[:half] + f"\n... [truncated {len(text) - max_chars} chars] ...\n" + text[-half:]


@dataclass
class AgentResponse:
    command: str
    status: str  # "ok" | "warn" | "fail"
    backend: str = "musa_s5000"
    summary: str = ""
    facts: dict[str, Any] = field(default_factory=dict)
    anomalies: list[dict[str, Any]] = field(default_factory=list)
    next_actions: list[str] = field(default_factory=list)
    artifacts: list[dict[str, str]] = field(default_factory=list)
    elapsed_ms: float = 0.0
    exit_code: int = EXIT_OK

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "toolkit_version": __version__,
            "command": self.command,
            "backend": self.backend,
            "status": self.status,
            "exit_code": self.exit_code,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "summary": self.summary,
            "facts": self.facts,
            "anomalies": self.anomalies,
            "next_actions": self.next_actions,
            "artifacts": self.artifacts,
        }

    def to_json(self, compact: bool = False) -> str:
        if compact:
            return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


class Timer:
    def __init__(self) -> None:
        self._t0 = time.monotonic()

    @property
    def elapsed_ms(self) -> float:
        return (time.monotonic() - self._t0) * 1000.0
