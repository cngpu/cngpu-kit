"""Abstract hardware backend contract for cngpu-kit."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    memory_used_mib: int
    memory_total_mib: int
    utilization_pct: int | None = None
    bus_id: str | None = None
    compute_pids: tuple[int, ...] = ()

    @property
    def is_idle(self) -> bool:
        return self.memory_used_mib <= 16 and not self.compute_pids

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "memory_used_mib": self.memory_used_mib,
            "memory_total_mib": self.memory_total_mib,
            "utilization_pct": self.utilization_pct,
            "bus_id": self.bus_id,
            "compute_pids": list(self.compute_pids),
            "idle": self.is_idle,
        }


class HardwareBackend(ABC):
    name: str
    card_id: str = "mtt_s5000"
    vendor: str
    arch: str
    visible_devices_env: str

    @abstractmethod
    def is_present(self) -> bool:
        """Return True if this GPU vendor runtime/CLI is detected on the host."""

    @abstractmethod
    def list_gpus(self) -> list[GPUInfo]:
        """Return live per-GPU status (index, VRAM, util, PIDs)."""

    def query_vram_used_mib(self) -> dict[int, int]:
        """Lightweight per-GPU memory_used_mib poll (default delegates to list_gpus)."""
        return {g.index: g.memory_used_mib for g in self.list_gpus()}

    @abstractmethod
    def hardware_invariants(self) -> dict[str, Any]:
        """Return empirically verified silicon constants and runtime limits."""

    @abstractmethod
    def collect_doctor_facts(
        self,
        quick: bool = False,
        *,
        require_gpu: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
        """Return (facts, anomalies, next_actions) for `cngpu doctor`."""
