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


def _parse_ppu_smi_q(text: str) -> tuple[dict[str, str | None], list[GPUInfo]]:
    meta: dict[str, str | None] = {
        "driver_version": None,
        "hggc_version": None,
        "sdk_version": None,
    }
    gpus: list[GPUInfo] = []
    cur: dict[str, Any] | None = None
    section: str | None = None

    def _flush() -> None:
        if cur is None:
            return
        total = cur.get("total_mib")
        used = cur.get("used_mib")
        if total is not None and used is not None:
            gpus.append(
                GPUInfo(
                    index=len(gpus),
                    name=str(cur.get("name") or "PPU-ZW810E"),
                    memory_used_mib=int(used),
                    memory_total_mib=int(total),
                    utilization_pct=cur.get("util_pct"),
                    bus_id=cur.get("bus_id"),
                )
            )

    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip(" "))

        if indent == 0 and ":" in stripped and not stripped.startswith("PPU "):
            k, v = [p.strip() for p in stripped.split(":", 1)]
            kl = k.lower()
            if kl == "driver version":
                meta["driver_version"] = v
            elif kl == "hggc version":
                meta["hggc_version"] = v
            elif kl == "sdk version":
                meta["sdk_version"] = v
            continue

        m_hdr = re.match(r"^PPU\s+([0-9A-Fa-f:.]+)\s*$", stripped)
        if indent == 0 and m_hdr:
            _flush()
            cur = {"bus_id": m_hdr.group(1)}
            section = None
            continue

        if cur is None:
            continue

        if ":" not in stripped:
            section = stripped.lower()
            continue

        k, v = [p.strip() for p in stripped.split(":", 1)]
        kl = k.lower()
        if kl == "product name":
            cur["name"] = v
        elif kl == "bus id" and not cur.get("bus_id"):
            cur["bus_id"] = v
        elif section == "memory usage":
            if kl == "total":
                cur["total_mib"] = _parse_int(v)
            elif kl == "used":
                cur["used_mib"] = _parse_int(v)
        elif section == "utilization":
            if kl in ("ppu", "core") and cur.get("util_pct") is None:
                cur["util_pct"] = _parse_int(v)

    _flush()
    return meta, gpus


def _parse_ppu_smi_table(text: str) -> list[GPUInfo]:
    """Fallback parser for plain `ppu-smi` summary table."""
    gpus: list[GPUInfo] = []
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^\|\s*(\d+)\s+(PPU-[\w-]+|[\w-]+)\s+.*?\|\s*([0-9A-Fa-f:.]+)\s*\|", ln)
        if not m:
            continue
        idx = int(m.group(1))
        name = m.group(2).strip()
        bus_id = m.group(3).strip()
        used, total, util = 0, 98304, None
        if i + 1 < len(lines):
            nxt = lines[i + 1]
            m_mem = re.search(r"(\d+)\s*MiB\s*/\s*(\d+)\s*MiB", nxt)
            if m_mem:
                used, total = int(m_mem.group(1)), int(m_mem.group(2))
            m_util = re.search(r"(\d+)\s*%", nxt)
            if m_util:
                util = int(m_util.group(1))
        gpus.append(GPUInfo(index=idx, name=name, memory_used_mib=used, memory_total_mib=total, utilization_pct=util, bus_id=bus_id))
    return gpus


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

    def _query_ppu_smi(self) -> tuple[dict[str, str | None], list[GPUInfo]]:
        smi = _find_ppu_smi()
        if not smi:
            return {}, []
        rc, out, _ = _run_cmd([smi, "-q"], timeout=8.0)
        if rc == 0 and out:
            meta, gpus = _parse_ppu_smi_q(out)
            if gpus:
                return meta, gpus
        rc2, out2, _ = _run_cmd([smi], timeout=8.0)
        if rc2 == 0 and out2:
            return {}, _parse_ppu_smi_table(out2)
        return {}, []

    def list_gpus(self) -> list[GPUInfo]:
        _, gpus = self._query_ppu_smi()
        return gpus

    def list_compute_apps(self) -> list[dict[str, Any]]:
        smi = _find_ppu_smi()
        if not smi:
            return []
        rc, out, _ = _run_cmd([smi], timeout=8.0)
        if rc != 0 or not out:
            return []
        apps: list[dict[str, Any]] = []
        in_procs = False
        for line in out.splitlines():
            if "Processes:" in line:
                in_procs = True
                continue
            if not in_procs or "No running processes" in line:
                continue
            m = re.match(r"^\|\s*(\d+)\s+\S+\s+\S+\s+(\d+)\s+\S+\s+(\S+)\s+(\d+)\s*MiB", line)
            if m:
                apps.append({
                    "gpu_index": int(m.group(1)),
                    "pid": int(m.group(2)),
                    "process_name": m.group(3),
                    "used_memory_mib": int(m.group(4)),
                })
        return apps

    def collect_doctor_facts(
        self,
        quick: bool = False,
        *,
        require_gpu: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
        anomalies: list[dict[str, Any]] = []
        next_actions: list[str] = []
        smi_meta, gpus = self._query_ppu_smi()
        if not gpus:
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
                "driver_version": smi_meta.get("driver_version"),
                "sdk_version": smi_meta.get("sdk_version"),
                "hggc_version": smi_meta.get("hggc_version"),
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
