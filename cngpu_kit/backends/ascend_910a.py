"""Huawei Ascend 910A (CANN / Atlas A1, 32 GB HBM) backend implementation."""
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

_ASCEND_TRACKED_PACKAGES = ("torch", "torch_npu", "diffusers", "sglang", "transformers")

ASCEND_910A_HARDWARE_INVARIANTS: dict[str, Any] = {
    "arch": "Atlas A1 (Ascend 910A)",
    "vram_gib_per_gpu": 32,
    "native_bf16": False,
    "native_complex64": False,
    "npu_smi_family_string_note": "npu-smi commonly prints 'Ascend910B' as the driver family string on 32 GB Ascend 910A hosts (ASCEND910A-SMI-001)",
    "upstream_reported_cann": "9.1.0",
    "upstream_reported_torch": "2.7.1 + torch_npu 2.7.1.post8",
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


def _parse_npu_smi_info(text: str) -> tuple[dict[str, Any], list[GPUInfo]]:
    """Parse `npu-smi info` table output into metadata + GPUInfo entries."""
    meta: dict[str, Any] = {}
    gpus: list[GPUInfo] = []

    m_ver = re.search(r"Version:\s*([^\s|]+)", text)
    if m_ver:
        meta["npu_smi_version"] = m_ver.group(1)

    pending: tuple[int, str] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        if "NPU" in line and "Health" in line:
            continue
        if "Chip" in line and "Bus-Id" in line:
            continue
        if "npu-smi" in line and "Version:" in line:
            continue

        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 3:
            continue

        # First row of an NPU block: "| <npu_id> <Name> | <Health> | <Power> <Temp> ... |"
        m_head = re.match(r"^(\d+)\s+([A-Za-z][A-Za-z0-9._-]*)$", cells[0])
        if m_head:
            idx = int(m_head.group(1))
            name = m_head.group(2)
            pending = (idx, name)
            continue

        # Second row of an NPU block: "| <chip> | <bus_id> | <aicore%> <mem_u>/<mem_t> <hbm_u>/<hbm_t> |"
        if pending is not None and re.match(r"^\d+$", cells[0]):
            idx, name = pending
            pending = None
            pairs = re.findall(r"(\d+)\s*/\s*(\d+)", cells[2])
            if not pairs:
                continue
            # Last pair on the row is HBM-Usage(MB) on 910-series hosts
            used_mib = int(pairs[-1][0])
            total_mib = int(pairs[-1][1])
            util_match = re.match(r"^(\d+)", cells[2])
            util_pct = int(util_match.group(1)) if util_match else None
            bus_id = cells[1] if cells[1] and cells[1].upper() != "NA" else None
            gpus.append(
                GPUInfo(
                    index=idx,
                    name=name,
                    memory_used_mib=used_mib,
                    memory_total_mib=total_mib,
                    utilization_pct=util_pct,
                    bus_id=bus_id,
                )
            )
    return meta, gpus


def _detect_cann_paths() -> dict[str, Any]:
    ascend_home = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    base = Path("/usr/local/Ascend")
    installs: list[str] = []
    if base.is_dir():
        for entry in sorted(base.iterdir()):
            if entry.is_dir() and (
                entry.name.startswith("cann")
                or entry.name == "ascend-toolkit"
            ):
                installs.append(str(entry))
    return {
        "ascend_home_path": ascend_home,
        "detected_dirs": installs,
        "npu_smi": shutil.which("npu-smi"),
        "acl_op_compiler_cache_dir": os.environ.get("ACL_OP_COMPILER_CACHE_DIR"),
    }


class Ascend910ABackend(HardwareBackend):
    name = "ascend_910a"
    card_id = "ascend_910a"
    vendor = "Huawei Ascend"
    arch = "Atlas A1 (910A)"
    visible_devices_env = "ASCEND_RT_VISIBLE_DEVICES"

    def is_present(self) -> bool:
        return (
            shutil.which("npu-smi") is not None
            or Path("/dev/davinci0").exists()
            or bool(os.environ.get("ASCEND_HOME_PATH"))
        )

    def hardware_invariants(self) -> dict[str, Any]:
        return dict(ASCEND_910A_HARDWARE_INVARIANTS)

    def list_gpus(self) -> list[GPUInfo]:
        smi = shutil.which("npu-smi")
        if not smi:
            return []
        rc, out, _ = _run_cmd([smi, "info"], timeout=6.0)
        if rc != 0 or not out:
            return []
        _, gpus = _parse_npu_smi_info(out)
        return gpus

    def collect_doctor_facts(
        self,
        quick: bool = False,
        *,
        require_gpu: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
        anomalies: list[dict[str, Any]] = []
        next_actions: list[str] = []
        smi_meta: dict[str, Any] = {}
        gpus: list[GPUInfo] = []

        smi = shutil.which("npu-smi")
        if smi:
            rc, out, _ = _run_cmd([smi, "info"], timeout=6.0)
            if rc == 0 and out:
                smi_meta, gpus = _parse_npu_smi_info(out)

        idle_gpus = [g.index for g in gpus if g.is_idle]
        busy_gpus = [g.index for g in gpus if not g.is_idle]

        if not gpus:
            anomalies.append({
                "severity": "error" if require_gpu else "warn",
                "code": "NO_ASCEND_NPU_DETECTED",
                "message": "npu-smi returned no Huawei Ascend NPU devices.",
            })

        # Flag ASCEND910A-SMI-001 disambiguation note when 32 GB HBM reports Ascend910B
        if any("910b" in g.name.lower() and 30000 <= g.memory_total_mib <= 34000 for g in gpus):
            anomalies.append({
                "severity": "info",
                "code": "ASCEND_910A_SMI_FAMILY_STRING",
                "kb_id": "ASCEND910A-SMI-001",
                "message": "npu-smi reports 'Ascend910B' on a ~32 GB HBM device — verify whether physical silicon is Ascend 910A (FP16 only, is_bf16_supported() == False).",
            })

        cann_info = _detect_cann_paths()
        cache_dir = cann_info.get("acl_op_compiler_cache_dir")
        if gpus and (not cache_dir or cache_dir.startswith("/tmp")):
            anomalies.append({
                "severity": "warn",
                "code": "ASCEND_EPHEMERAL_OP_CACHE",
                "kb_id": "ASCEND910A-COMPILE-001",
                "message": "ACL_OP_COMPILER_CACHE_DIR is unset or under /tmp; NPU operator graphs will recompile after restarts.",
            })
            next_actions.append("Export ACL_OP_COMPILER_CACHE_DIR to a persistent directory and bucket dynamic prompt lengths.")

        pkgs = {p: _pkg_ver(p) for p in _ASCEND_TRACKED_PACKAGES}
        facts: dict[str, Any] = {
            "doctor_provider": "builtin",
            "card": "ascend-910a",
            "host": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "executable": sys.executable,
            },
            "cann": {
                **cann_info,
                **smi_meta,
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
                "ASCEND_RT_VISIBLE_DEVICES": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                "ASCEND_HOME_PATH": os.environ.get("ASCEND_HOME_PATH"),
                "ACL_OP_COMPILER_CACHE_DIR": cache_dir,
            },
        }
        return facts, anomalies, next_actions
