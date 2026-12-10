"""Hygon DCU Z100 / Z100L (gfx906 / DTK 26.04 / ROCm-like) backend implementation."""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version as pkg_version
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any

from .base import GPUInfo, HardwareBackend

_DCU_TRACKED_PACKAGES = ("torch", "vllm", "triton")

DCU_Z100_HARDWARE_INVARIANTS: dict[str, Any] = {
    "arch": "gfx906",
    "compute_units": 60,
    "vram_gib_per_gpu": 32,
    "pcie_link": "PCIe 4.0 x16",
    "native_mfma": False,
    "native_fp8": False,
    "verified_dtk": "26.04 (HIP 6.3.26113)",
    "verified_python": "3.10 (cp310 DTK wheels)",
}


def _run_cmd(args: list[str], timeout: float = 6.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"not found: {args[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"timed out after {timeout}s"
    except OSError as exc:
        return 1, "", str(exc)


def _pkg_ver(name: str) -> str | None:
    try:
        return pkg_version(name)
    except PackageNotFoundError:
        return None


def _parse_int(tok: str) -> int | None:
    m = re.search(r"-?\d+", tok)
    return int(m.group(0)) if m else None


class HygonDcuBackend(HardwareBackend):
    name = "hygon_dcu"
    card_id = "dcu_z100"
    vendor = "Hygon"
    arch = "gfx906"
    visible_devices_env = "HIP_VISIBLE_DEVICES"

    def is_present(self) -> bool:
        return (
            shutil.which("hy-smi") is not None
            or Path("/opt/dtk").exists()
            or bool(os.environ.get("DTK_ROOT"))
        )

    def hardware_invariants(self) -> dict[str, Any]:
        return dict(DCU_Z100_HARDWARE_INVARIANTS)

    def list_gpus(self) -> list[GPUInfo]:
        smi = shutil.which("hy-smi") or shutil.which("rocm-smi")
        if not smi:
            return []
        rc, out, _ = _run_cmd([smi, "--showmeminfo", "vram", "--csv"], timeout=6.0)
        if rc != 0 or not out:
            return []
        gpus: list[GPUInfo] = []
        for line in out.splitlines():
            if line.lower().startswith("device") or "," not in line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            idx = _parse_int(parts[0])
            total_b = _parse_int(parts[1])
            used_b = _parse_int(parts[2])
            if idx is None or total_b is None or used_b is None:
                continue
            # Handle bytes vs MiB heuristic
            total_mib = total_b // (1024 * 1024) if total_b > 1_000_000 else total_b
            used_mib = used_b // (1024 * 1024) if used_b > 1_000_000 else used_b
            gpus.append(GPUInfo(index=idx, name="Hygon DCU Z100", memory_used_mib=used_mib, memory_total_mib=total_mib))
        return gpus

    def collect_doctor_facts(
        self,
        quick: bool = False,
        *,
        require_gpu: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
        anomalies: list[dict[str, Any]] = []
        next_actions: list[str] = []
        gpus = self.list_gpus()
        idle_gpus = [g.index for g in gpus if g.is_idle]
        busy_gpus = [g.index for g in gpus if not g.is_idle]

        if not gpus:
            anomalies.append({
                "severity": "error" if require_gpu else "warn",
                "code": "NO_HYGON_DCU_DETECTED",
                "message": "hy-smi/rocm-smi returned no Hygon DCU devices.",
            })

        dtk_root = os.environ.get("DTK_ROOT")
        opt_dtk = Path("/opt/dtk")
        opt_dtk_target = str(opt_dtk.resolve()) if opt_dtk.exists() else None
        if opt_dtk_target and "26.10" in opt_dtk_target and not dtk_root:
            anomalies.append({
                "severity": "warn",
                "code": "DTK_VERSION_MISMATCH_2610_VS_2604",
                "kb_id": "DCU-DTK-001",
                "message": f"/opt/dtk resolves to {opt_dtk_target} (DTK 26.10) while verified z100-vllm wheels require DTK 26.04.",
            })
            next_actions.append("Export DTK_ROOT pointing to DTK 26.04 (not /opt/dtk 26.10 libhipblas.so.3).")

        pkgs = {p: _pkg_ver(p) for p in _DCU_TRACKED_PACKAGES}
        facts: dict[str, Any] = {
            "doctor_provider": "builtin",
            "card": "dcu-z100",
            "host": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "executable": sys.executable,
            },
            "dtk": {
                "dtk_root": dtk_root,
                "opt_dtk_target": opt_dtk_target,
                "hy_smi": shutil.which("hy-smi"),
            },
            "gpus": {
                "count": len(gpus),
                "idle_indices": idle_gpus,
                "busy_indices": busy_gpus,
                "devices": [g.to_dict() for g in gpus],
            },
            "python_packages": {k: v for k, v in pkgs.items() if v is not None},
            "hardware_invariants": self.hardware_invariants(),
            "env": {
                "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
                "DTK_ROOT": dtk_root,
            },
        }
        return facts, anomalies, next_actions
