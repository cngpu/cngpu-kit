"""Alibaba T-Head Zhenwu 810E PPU (ppu_10 / SAIL / HGCC) backend implementation."""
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

_PPU_TRACKED_PACKAGES = (
    "torch",
    "vllm",
    "vllm-sail",
    "sglang",
    "triton",
    "lmcache",
    "zw810e-infra",
    "ppu-opt",
)

PPU_810E_HARDWARE_INVARIANTS: dict[str, Any] = {
    "arch": "ppu_10",
    "cuda_arch_compat": "sm_80",
    "hgcc_target": "ppu001",
    "multiprocessors": 64,
    "vram_gib_per_gpu": 96,
    "l2_cache_mb": 64.0,
    "bf16_gemm_peak_tflops": 132.2,
    "int8_tensor_core_peak_tops": 260.7,
    "native_fp8_scaled_mm": False,
    "vmm_granularity_mb": 8,
    "vsolar_mr_cap_mib": 64,
    "pcie_link": "PCIe Gen5 x8",
    "rdma_nic": "vsolar_0 (300 Gb/s SolarRDMA)",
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


def _find_ppu_smi() -> str | None:
    return shutil.which("ppu-smi") or (
        "/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi"
        if Path("/usr/local/PPU_SDK/ppu-smi/bin/ppu-smi").is_file()
        else None
    )


def _pkg_ver(name: str) -> str | None:
    try:
        return pkg_version(name)
    except PackageNotFoundError:
        return None


def _parse_int(tok: str) -> int | None:
    m = re.search(r"-?\d+", tok)
    return int(m.group(0)) if m else None


class Ppu810eBackend(HardwareBackend):
    name = "ppu_810e"
    card_id = "thead_zhenwu_810e"
    vendor = "Alibaba T-Head"
    arch = "ppu_10"
    visible_devices_env = "CUDA_VISIBLE_DEVICES"

    def is_present(self) -> bool:
        return (
            _find_ppu_smi() is not None
            or Path("/usr/local/PPU_SDK").is_dir()
            or Path("/dev/ppu0").exists()
        )

    def hardware_invariants(self) -> dict[str, Any]:
        return dict(PPU_810E_HARDWARE_INVARIANTS)

    def list_gpus(self) -> list[GPUInfo]:
        smi = _find_ppu_smi() or shutil.which("nvidia-smi")
        if not smi:
            return []
        rc, out, _ = _run_cmd(
            [
                smi,
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,pci.bus_id",
                "--format=csv,noheader",
            ],
            timeout=8.0,
        )
        if rc != 0 or not out:
            return []
        gpus: list[GPUInfo] = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            idx = _parse_int(parts[0])
            used = _parse_int(parts[2])
            total = _parse_int(parts[3])
            util = _parse_int(parts[4]) if len(parts) > 4 else None
            bus_id = parts[5] if len(parts) > 5 else None
            if idx is None or used is None or total is None:
                continue
            gpus.append(
                GPUInfo(
                    index=idx,
                    name=parts[1],
                    memory_used_mib=used,
                    memory_total_mib=total,
                    utilization_pct=util,
                    bus_id=bus_id,
                )
            )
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

        ppu_opt_report: dict[str, Any] | None = None
        doctor_provider = "builtin"
        if not quick:
            try:
                import ppu_opt.doctor as _ppu_doc

                ppu_opt_report = _ppu_doc.run_doctor()
                doctor_provider = "ppu_opt"
            except Exception:
                ppu_opt_report = None

        if not gpus:
            anomalies.append({
                "severity": "error" if require_gpu else "warn",
                "code": "NO_PPU_DEVICE_DETECTED",
                "message": "ppu-smi/nvidia-smi returned no PPU devices (running on CPU host or PPU driver unavailable).",
            })
        elif not idle_gpus:
            anomalies.append({
                "severity": "warn",
                "code": "ALL_GPUS_BUSY",
                "message": f"All {len(gpus)} PPU device(s) have active VRAM usage: {busy_gpus}.",
            })

        sdk_root = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
        ld_path = os.environ.get("LD_LIBRARY_PATH", "")
        if ppu_opt_report is not None:
            for chk in ppu_opt_report.get("checks", []):
                st = chk.get("status")
                if st in ("warn", "fail"):
                    sev = "error" if (st == "fail" and require_gpu) else "warn"
                    anomalies.append({
                        "severity": sev,
                        "code": f"PPU_{str(chk.get('name', 'CHECK')).upper()}",
                        "message": str(chk.get("summary", "")),
                    })
                    if chk.get("remediation"):
                        next_actions.append(str(chk["remediation"]))
        else:
            if gpus and (not os.environ.get("PPU_SDK") or "/usr/local/PPU_SDK" not in ld_path):
                anomalies.append({
                    "severity": "warn",
                    "code": "PPU_ENVSETUP_NOT_SOURCED",
                    "kb_id": "PPU-ENV-001",
                    "message": "PPU_SDK envsetup.sh does not appear to be sourced.",
                })
                next_actions.append("Run `source /usr/local/PPU_SDK/envsetup.sh` before compiling or importing torch.")
            alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
            if "expandable_segments:True" in alloc_conf or "expandable_segments:true" in alloc_conf:
                anomalies.append({
                    "severity": "warn",
                    "code": "PPU_EXPANDABLE_SEGMENTS_RDMA_CONFLICT",
                    "kb_id": "PPU-VMM-001",
                    "message": "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True conflicts with vsolar_0 Barex RDMA/IPC on 810E.",
                })
                next_actions.append("Unset expandable_segments:True for RDMA/IPC workloads on Zhenwu 810E.")

        pkgs = {p: _pkg_ver(p) for p in _PPU_TRACKED_PACKAGES}
        installed_pkgs = {k: v for k, v in pkgs.items() if v is not None}

        facts: dict[str, Any] = {
            "doctor_provider": doctor_provider,
            "card": "thead-zhenwu-810e",
            "host": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "executable": sys.executable,
            },
            "ppu": {
                "ppu_sdk": str(sdk_root),
                "ppu_sdk_exists": sdk_root.is_dir(),
                "ppu_smi": _find_ppu_smi(),
                "hgcc": shutil.which("hgcc") or (str(sdk_root / "bin" / "hgcc") if (sdk_root / "bin" / "hgcc").is_file() else None),
            },
            "gpus": {
                "count": len(gpus),
                "idle_indices": idle_gpus,
                "busy_indices": busy_gpus,
                "devices": [g.to_dict() for g in gpus],
            },
            "python_packages": installed_pkgs,
            "hardware_invariants": self.hardware_invariants(),
            "env": {
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "PPU_SDK": os.environ.get("PPU_SDK"),
                "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                "TMPDIR": os.environ.get("TMPDIR"),
                "TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR"),
            },
        }
        if ppu_opt_report is not None:
            facts["ppu_opt_report"] = ppu_opt_report
        return facts, anomalies, next_actions
