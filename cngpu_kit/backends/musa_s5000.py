"""Moore Threads MTT S5000 (mp_31 / MUSA 5.2+) backend implementation."""
from __future__ import annotations

import ctypes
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

_MUSA_LIBS = ("libmusart.so.5", "libmusa.so", "libmupti.so", "libmccl.so")
_DRIVER_ATTRS = {
    "VMM_SUPPORTED": 102,
    "DMA_BUF_SUPPORTED": 124,
    "GPUDIRECT_RDMA_SUPPORTED": 116,
}
_TRACKED_PACKAGES = (
    "torch",
    "torch-musa",
    "torchada",
    "vllm",
    "vllm-musa",
    "sglang",
    "mate",
    "warp-lang",
    "mujoco",
    "mujoco-warp",
    "mjlab",
    "rsl-rl-lib",
    "viser",
    "s5000-infer-opt",
)

# Empirically measured on 8x MTT S5000 (PH100, mp_31, MUSA 5.2.0) across
# s5000-infra, s5000-sim-lab, cycles_musa, commx_musa, deepinfer_musa, specserve_musa.
S5000_HARDWARE_INVARIANTS: dict[str, Any] = {
    "arch": "mp_31",
    "vram_gib_per_gpu": 80,
    "l2_cache_mb": 60.0,
    "l2_bandwidth_gb_s": 3006.4,
    "hbm_bandwidth_gb_s": 1334.8,
    "bf16_gemm_peak_tflops": 379.4,
    "fp8_deepgemm_peak_tflops": 694.5,
    "pcie_gen5_pinned_dma_gb_s": {"h2d": 56.05, "d2h": 56.79},
    "eager_launch_us": 16.04,
    "graph_launch_us": 1.94,
    "live_musa_graph_cap": 1900,
    "car_vs_mccl_crossover_mb": 64,
    "max_texture2d_linear_pitch_bytes": 65408,
    "tce_e8m0_scale_window": [122, 133],
    "mp31_reg_spill_danger_temp_regs": 240,
}


def _run_cmd(args: list[str], timeout: float = 8.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"not found: {args[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"timed out after {timeout}s: {' '.join(args)}"
    except OSError as exc:
        return 1, "", str(exc)


def _pkg_ver(name: str) -> str | None:
    try:
        return pkg_version(name)
    except PackageNotFoundError:
        return None


def _parse_int(token: str) -> int | None:
    m = re.search(r"-?\d+", token)
    return int(m.group(0)) if m else None


def _load_musa_driver() -> tuple[ctypes.CDLL | None, dict[str, Any]]:
    lib_status: dict[str, Any] = {}
    musa_driver = None
    musa_lib_dir = Path(os.environ.get("MUSA_HOME", "/usr/local/musa")) / "lib"

    for lib_name in _MUSA_LIBS:
        loaded = None
        err = None
        for candidate in (lib_name, str(musa_lib_dir / lib_name)):
            try:
                loaded = ctypes.CDLL(candidate)
                break
            except OSError as exc:
                err = str(exc)
        if loaded is not None:
            lib_status[lib_name] = {"status": "ok"}
            if lib_name == "libmusa.so":
                musa_driver = loaded
        else:
            lib_status[lib_name] = {"status": "missing", "error": err}
    return musa_driver, lib_status


def _query_driver_attributes(driver: ctypes.CDLL | None, bus_id: str | None) -> dict[str, int | None]:
    out: dict[str, int | None] = {k: None for k in _DRIVER_ATTRS}
    if driver is None:
        return out
    try:
        if hasattr(driver, "muInit") and driver.muInit(0) != 0:
            return out
        dev = ctypes.c_int(0)
        if bus_id and hasattr(driver, "muDeviceGetByPCIBusId"):
            rc = driver.muDeviceGetByPCIBusId(ctypes.byref(dev), bus_id.encode("ascii"))
            if rc != 0:
                dev = ctypes.c_int(0)
        elif hasattr(driver, "muDeviceGet"):
            if driver.muDeviceGet(ctypes.byref(dev), 0) != 0:
                return out
        if hasattr(driver, "muDeviceGetAttribute"):
            for name, attr_id in _DRIVER_ATTRS.items():
                val = ctypes.c_int(0)
                if driver.muDeviceGetAttribute(ctypes.byref(val), attr_id, dev) == 0:
                    out[name] = int(val.value)
    except Exception:
        pass
    return out


def _check_peermem_safe() -> dict[str, Any]:
    """Check mt_peermem safely via /proc/modules only (never read /sys/.../mt_peermem/*)."""
    proc_mod = Path("/proc/modules")
    if not proc_mod.is_file():
        return {"status": "unavailable"}
    try:
        text = proc_mod.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        return {"status": "error", "error": str(exc)}
    loaded = [
        line.split()[0]
        for line in text.splitlines()
        if line and line.split()[0] in ("mt_peermem", "mt_peer_mem", "mtgpu")
    ]
    has_peer = any(m in ("mt_peermem", "mt_peer_mem") for m in loaded)
    return {
        "status": "ok" if has_peer else "not_loaded",
        "modules": loaded,
    }


def _check_egl_icd() -> dict[str, Any]:
    search_dirs = [
        Path("/usr/share/glvnd/egl_vendor.d"),
        Path("/etc/glvnd/egl_vendor.d"),
        Path("/usr/share/vulkan/icd.d"),
    ]
    found: list[str] = []
    for d in search_dirs:
        if d.is_dir():
            for p in sorted(d.glob("*.json")):
                found.append(str(p))
    has_musa_icd = any("musa" in f.lower() or "mthreads" in f.lower() for f in found)
    return {
        "has_gpu_icd": has_musa_icd,
        "icd_files": found,
        "headless_server": not has_musa_icd,
    }


def _check_roce_hcas() -> dict[str, Any]:
    ib_root = Path("/sys/class/infiniband")
    if not ib_root.is_dir():
        return {"count": 0, "hcas": []}
    hcas: list[dict[str, Any]] = []
    for dev in sorted(ib_root.iterdir()):
        if not dev.is_dir():
            continue
        state_file = dev / "ports" / "1" / "state"
        rate_file = dev / "ports" / "1" / "rate"
        state = state_file.read_text(errors="ignore").strip() if state_file.is_file() else "unknown"
        rate = rate_file.read_text(errors="ignore").strip() if rate_file.is_file() else "unknown"
        hcas.append({"name": dev.name, "state": state, "rate": rate})
    return {"count": len(hcas), "hcas": hcas}


def _probe_python_module_abi(module: str, pkg_hint: str) -> dict[str, Any]:
    rc, _, err = _run_cmd([sys.executable, "-c", f"import {module}"], timeout=15.0)
    if rc == 0:
        return {"status": "ok"}
    if "libmusart.so.4" in err:
        return {"status": "stale_musa_abi", "error": err.splitlines()[-1]}
    if f"No module named '{module.split('.')[0]}'" in err or f"No module named '{pkg_hint}'" in err:
        return {"status": "not_installed"}
    last = err.splitlines()[-1] if err else f"exit={rc}"
    return {"status": "error", "error": last}


class MusaS5000Backend(HardwareBackend):
    name = "musa_s5000"
    card_id = "mtt_s5000"
    vendor = "Moore Threads"
    arch = "mp_31"
    visible_devices_env = "MUSA_VISIBLE_DEVICES"

    def is_present(self) -> bool:
        return (
            shutil.which("mthreads-gmi") is not None
            or Path("/usr/local/musa").exists()
            or Path("/dev/musa0").exists()
        )

    def hardware_invariants(self) -> dict[str, Any]:
        return dict(S5000_HARDWARE_INVARIANTS)

    def _query_compute_pids(self) -> dict[str, list[int]]:
        """Map GPU bus_id or index -> list of running compute PIDs."""
        pids_by_bus: dict[str, list[int]] = {}
        rc, out, _ = _run_cmd(
            ["mthreads-gmi", "--query-compute-apps=gpu_bus_id,pid", "--format=csv,noheader"],
            timeout=6.0,
        )
        if rc != 0 or not out:
            return pids_by_bus
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                pid = _parse_int(parts[1])
                if pid is not None:
                    pids_by_bus.setdefault(parts[0], []).append(pid)
        return pids_by_bus

    def list_gpus(self) -> list[GPUInfo]:
        rc, out, _ = _run_cmd(
            [
                "mthreads-gmi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,pci.bus_id",
                "--format=csv,noheader",
            ],
            timeout=8.0,
        )
        if rc != 0 or not out:
            # Fallback to minimal query supported by older mthreads-gmi builds
            rc2, out2, _ = _run_cmd(
                ["mthreads-gmi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"],
                timeout=8.0,
            )
            if rc2 != 0 or not out2:
                return []
            gpus: list[GPUInfo] = []
            for line in out2.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3:
                    continue
                idx = _parse_int(parts[0])
                used = _parse_int(parts[1])
                util = _parse_int(parts[2])
                if idx is not None and used is not None:
                    gpus.append(
                        GPUInfo(
                            index=idx,
                            name="MTT S5000",
                            memory_used_mib=used,
                            memory_total_mib=81920,
                            utilization_pct=util,
                        )
                    )
            return gpus

        pids_by_bus = self._query_compute_pids()
        gpus = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            idx = _parse_int(parts[0])
            name = parts[1]
            used = _parse_int(parts[2])
            total = _parse_int(parts[3])
            util = _parse_int(parts[4]) if len(parts) > 4 else None
            bus_id = parts[5] if len(parts) > 5 else None
            if idx is None or used is None or total is None:
                continue
            pids = tuple(pids_by_bus.get(bus_id, [])) if bus_id else ()
            gpus.append(
                GPUInfo(
                    index=idx,
                    name=name,
                    memory_used_mib=used,
                    memory_total_mib=total,
                    utilization_pct=util,
                    bus_id=bus_id,
                    compute_pids=pids,
                )
            )
        return gpus

    def query_vram_used_mib(self) -> dict[int, int]:
        """Single lightweight mthreads-gmi poll (avoids query-compute-apps fork during monitoring)."""
        rc, out, _ = _run_cmd(
            ["mthreads-gmi", "--query-gpu=index,memory.used", "--format=csv,noheader"],
            timeout=6.0,
        )
        if rc != 0 or not out:
            return {}
        res: dict[int, int] = {}
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            idx = _parse_int(parts[0])
            used = _parse_int(parts[1])
            if idx is not None and used is not None:
                res[idx] = used
        return res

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

        musa_home = os.environ.get("MUSA_HOME", "/usr/local/musa")
        llvm_nm_bin = shutil.which("llvm-nm") or (
            str(Path(musa_home) / "bin" / "llvm-nm") if (Path(musa_home) / "bin" / "llvm-nm").is_file() else None
        )
        egl = _check_egl_icd()

        # Delegate deep runtime diagnostics to s5000_opt.doctor when installed (single source of truth).
        s5000_opt_report: dict[str, Any] | None = None
        doctor_provider = "builtin"
        if not quick:
            try:
                import s5000_opt.doctor as _s5000_doctor

                s5000_opt_report = _s5000_doctor.run_doctor()
                doctor_provider = "s5000_opt"
            except Exception:
                s5000_opt_report = None

        if s5000_opt_report is not None:
            mcc_info = s5000_opt_report.get("mcc", {})
            mcc_bin = mcc_info.get("path")
            mcc_ver_raw = mcc_info.get("version")
            mcc_ver = mcc_ver_raw.splitlines()[0] if isinstance(mcc_ver_raw, str) and mcc_ver_raw else None
            lib_status = {
                k: ({"status": "ok"} if v.get("loadable") else {"status": "missing", "error": v.get("error")})
                for k, v in s5000_opt_report.get("libraries", {}).items()
            }
            opt_devs = s5000_opt_report.get("gpu", {}).get("devices", [])
            if opt_devs and isinstance(opt_devs[0].get("driver_attributes"), dict):
                driver_attrs = {
                    k: (int(v) if isinstance(v, bool) else v)
                    for k, v in opt_devs[0]["driver_attributes"].items()
                }
            else:
                driver_dll, _ = _load_musa_driver()
                driver_attrs = _query_driver_attributes(driver_dll, gpus[0].bus_id if gpus else None)
            rdma_raw = s5000_opt_report.get("rdma", {})
            peermem = {
                "status": "ok" if rdma_raw.get("mt_peermem") else "not_loaded",
                "modules": ["mt_peermem"] if rdma_raw.get("mt_peermem") else [],
            }
            roce_ports = rdma_raw.get("rocev2_ports", [])
            roce = {
                "count": len(roce_ports),
                "hcas": [
                    {"name": p.get("adapter"), "port": p.get("port"), "state": p.get("state"), "rate": p.get("rate")}
                    for p in roce_ports
                ],
            }
            abi_probes = dict(s5000_opt_report.get("abi", {}))
            jit_cache = s5000_opt_report.get("jit_cache")
        else:
            mcc_bin = shutil.which("mcc") or (str(Path(musa_home) / "bin" / "mcc") if (Path(musa_home) / "bin" / "mcc").is_file() else None)
            mcc_ver = None
            if mcc_bin:
                rc, out, _ = _run_cmd([mcc_bin, "--version"], timeout=5.0)
                if rc == 0 and out:
                    mcc_ver = out.splitlines()[0]
            driver_dll, lib_status = _load_musa_driver()
            first_bus = gpus[0].bus_id if gpus else None
            driver_attrs = _query_driver_attributes(driver_dll, first_bus)
            peermem = _check_peermem_safe()
            roce = _check_roce_hcas()
            abi_probes = {}
            if not quick:
                for mod, pkg in (("deep_ep", "deep_ep"), ("mooncake.engine", "mooncake")):
                    abi_probes[mod] = _probe_python_module_abi(mod, pkg)
            jit_cache = None

        packages = {pkg: _pkg_ver(pkg) for pkg in _TRACKED_PACKAGES}
        installed_packages = {k: v for k, v in packages.items() if v is not None}

        # Anomaly analysis tailored specifically for MTT S5000 agents
        if not gpus:
            anomalies.append({
                "severity": "error" if require_gpu else "warn",
                "code": "NO_MUSA_GPU_DETECTED",
                "message": "mthreads-gmi returned no GPUs (running on CPU host or MUSA driver unavailable).",
            })
        elif not idle_gpus:
            anomalies.append({
                "severity": "warn",
                "code": "ALL_GPUS_BUSY",
                "message": f"All {len(gpus)} GPUs currently have active VRAM/processes: {busy_gpus}.",
            })
            next_actions.append("Wait for an idle GPU or inspect running PIDs before launching benchmarks.")

        missing_libs = [k for k, v in lib_status.items() if v.get("status") != "ok"]
        if missing_libs and gpus:
            anomalies.append({
                "severity": "warn",
                "code": "MISSING_MUSA_LIBS",
                "message": f"Could not dlopen MUSA libraries: {missing_libs}.",
            })
            next_actions.append(f'Export LD_LIBRARY_PATH="{musa_home}/lib:$LD_LIBRARY_PATH".')

        for mod, probe in abi_probes.items():
            if probe.get("status") == "stale_musa_abi":
                anomalies.append({
                    "severity": "warn",
                    "code": "STALE_LIBMUSART_SO_4",
                    "message": f"{mod} links legacy libmusart.so.4 on MUSA 5.2.",
                    "kb_id": "S5000-ABI-001",
                })
                next_actions.append(f"Run `cngpu kb match --query libmusart.so.4` for the MUSA 5.2 rebuild patch for {mod}.")

        if isinstance(jit_cache, dict):
            for cache_name, info in jit_cache.items():
                if info.get("empty_files"):
                    anomalies.append({
                        "severity": "warn",
                        "code": "EMPTY_JIT_SHARED_OBJECT",
                        "message": f"s5000_opt JIT cache `{cache_name}` has 0-byte .so files: {info['empty_files'][:3]}",
                    })
                elif not info.get("writable", True):
                    anomalies.append({
                        "severity": "warn",
                        "code": "JIT_CACHE_READONLY",
                        "message": f"s5000_opt JIT cache `{cache_name}` is not writable: {info.get('path')}",
                    })

        if egl["headless_server"] and gpus:
            anomalies.append({
                "severity": "info",
                "code": "HEADLESS_NO_EGL_ICD",
                "message": "No MUSA EGL/Vulkan ICD detected (standard for 5.2.0-server).",
                "kb_id": "S5000-SIM-003",
            })
            next_actions.append("For MuJoCo/MjLab robotics, set MUJOCO_GL=disable and use MusaBatchCamera or Viser.")

        facts: dict[str, Any] = {
            "doctor_provider": doctor_provider,
            "host": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "executable": sys.executable,
            },
            "musa": {
                "musa_home": musa_home,
                "mcc": mcc_bin,
                "mcc_version": mcc_ver,
                "llvm_nm": llvm_nm_bin,
                "libraries": lib_status,
                "driver_attributes": driver_attrs,
                "peermem": peermem,
                "egl_icd": egl,
            },
            "gpus": {
                "count": len(gpus),
                "idle_indices": idle_gpus,
                "busy_indices": busy_gpus,
                "devices": [g.to_dict() for g in gpus],
            },
            "network": {
                "roce_hcas": roce,
            },
            "python_packages": installed_packages,
            "abi_probes": abi_probes,
            "hardware_invariants": self.hardware_invariants(),
            "env": {
                "MUSA_VISIBLE_DEVICES": os.environ.get("MUSA_VISIBLE_DEVICES"),
                "S5000_OPT_ENABLE": os.environ.get("S5000_OPT_ENABLE"),
                "MUSA_USERQ": os.environ.get("MUSA_USERQ"),
                "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
                "WARP_CACHE_PATH": os.environ.get("WARP_CACHE_PATH"),
            },
        }
        if jit_cache is not None:
            facts["jit_cache"] = jit_cache
        return facts, anomalies, next_actions
