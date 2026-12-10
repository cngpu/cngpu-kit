"""Executable static & micro probes for Alibaba T-Head Zhenwu 810E (PPU-ZW810E / ppu_10).

All PPU errata ship with `calibrated_positive: null` until live-calibrated on 810E
silicon, so the selftest calibration gate prevents any uncalibrated negative result
from falsely emitting `absent`.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

from ..schema import Timer
from .base import (
    VERDICT_ABSENT,
    VERDICT_INCONCLUSIVE,
    VERDICT_PRESENT,
    VERDICT_SKIPPED,
    ProbeResult,
    register_probe,
)


def _get_mount_fstype(target_path: str) -> str | None:
    try:
        p_str = str(Path(target_path).resolve())
    except OSError:
        p_str = target_path
    best_mount = ""
    best_fs: str | None = None
    try:
        with open("/proc/mounts", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp, fstype = parts[1], parts[2]
                if p_str == mp or p_str.startswith(mp.rstrip("/") + "/"):
                    if len(mp) >= len(best_mount):
                        best_mount = mp
                        best_fs = fstype
    except OSError:
        return None
    return best_fs


def _has_ppu_host() -> bool:
    return (
        Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK")).exists()
        or shutil.which("ppu-smi") is not None
        or shutil.which("hgcc") is not None
    )


@register_probe("static_ppu_envsetup")
def probe_ppu_envsetup(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    timer = Timer()
    sdk_dir = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    if not sdk_dir.exists():
        return ProbeResult(
            kb_id=entry["id"], suite="static", kind="static", verdict=VERDICT_SKIPPED,
            elapsed_ms=timer.elapsed_ms, detail=f"PPU_SDK directory not present ({sdk_dir}).",
        )
    env_sdk = os.environ.get("PPU_SDK", "")
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    has_ld = (str(sdk_dir / "lib") in ld) or (str(sdk_dir / "CUDA_SDK" / "lib64") in ld)
    if not env_sdk or not has_ld:
        return ProbeResult(
            kb_id=entry["id"], suite="static", kind="static", verdict=VERDICT_PRESENT,
            elapsed_ms=timer.elapsed_ms,
            detail="PPU_SDK exists on host but envsetup.sh is not active in PPU_SDK / LD_LIBRARY_PATH.",
            evidence={"PPU_SDK": env_sdk or None, "ld_configured": has_ld},
        )
    return ProbeResult(
        kb_id=entry["id"], suite="static", kind="static", verdict=VERDICT_ABSENT,
        elapsed_ms=timer.elapsed_ms, detail="PPU_SDK and LD_LIBRARY_PATH are configured.",
        evidence={"PPU_SDK": env_sdk, "ld_configured": True},
    )


@register_probe("static_ppu_hgcc_arch")
def probe_ppu_hgcc_arch(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    timer = Timer()
    hgcc = shutil.which("hgcc") or (
        "/usr/local/PPU_SDK/bin/hgcc" if Path("/usr/local/PPU_SDK/bin/hgcc").is_file() else None
    )
    if not hgcc:
        return ProbeResult(
            kb_id=entry["id"], suite="static", kind="static", verdict=VERDICT_SKIPPED,
            elapsed_ms=timer.elapsed_ms, detail="hgcc not installed on this host.",
        )
    try:
        proc = subprocess.run([hgcc, "--help"], capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return ProbeResult(
            kb_id=entry["id"], suite="static", kind="static", verdict=VERDICT_INCONCLUSIVE,
            elapsed_ms=timer.elapsed_ms, detail=f"hgcc --help failed: {exc}",
        )
    m = re.search(r"--gpu-architecture=.*?default:\s*([a-zA-Z0-9_]+)", proc.stdout + "\n" + proc.stderr)
    if not m:
        return ProbeResult(
            kb_id=entry["id"], suite="static", kind="static", verdict=VERDICT_INCONCLUSIVE,
            elapsed_ms=timer.elapsed_ms, detail="Could not parse default --gpu-architecture from hgcc --help.",
        )
    default_arch = m.group(1)
    verdict = VERDICT_PRESENT if default_arch != "ppu001" else VERDICT_ABSENT
    return ProbeResult(
        kb_id=entry["id"], suite="static", kind="static", verdict=verdict,
        elapsed_ms=timer.elapsed_ms,
        detail=f"hgcc default --gpu-architecture={default_arch} (810E requires ppu001).",
        evidence={"hgcc": hgcc, "default_arch": default_arch},
    )


@register_probe("static_ppu_alloc_conf")
def probe_ppu_alloc_conf(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    timer = Timer()
    if not _has_ppu_host():
        return ProbeResult(
            kb_id=entry["id"], suite="static", kind="static", verdict=VERDICT_SKIPPED,
            elapsed_ms=timer.elapsed_ms, detail="Not a PPU host (PPU_SDK/ppu-smi/hgcc absent).",
        )
    alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments:true" in alloc_conf.lower():
        return ProbeResult(
            kb_id=entry["id"], suite="static", kind="static", verdict=VERDICT_PRESENT,
            elapsed_ms=timer.elapsed_ms,
            detail="PYTORCH_CUDA_ALLOC_CONF enables expandable_segments:True (conflicts with Barex RDMA/IPC).",
            evidence={"PYTORCH_CUDA_ALLOC_CONF": alloc_conf},
        )
    return ProbeResult(
        kb_id=entry["id"], suite="static", kind="static", verdict=VERDICT_ABSENT,
        elapsed_ms=timer.elapsed_ms,
        detail="expandable_segments:True is not set in PYTORCH_CUDA_ALLOC_CONF.",
        evidence={"PYTORCH_CUDA_ALLOC_CONF": alloc_conf},
    )


@register_probe("static_ppu_cpfs_cache")
def probe_ppu_cpfs_cache(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    timer = Timer()
    if not _has_ppu_host():
        return ProbeResult(
            kb_id=entry["id"], suite="static", kind="static", verdict=VERDICT_SKIPPED,
            elapsed_ms=timer.elapsed_ms, detail="Not a PPU host (PPU_SDK/ppu-smi/hgcc absent).",
        )
    network_fs = {"nfs", "nfs4", "cpfs", "lustre", "gpfs", "fuse.cpfs", "cifs", "smb3"}
    bad: dict[str, dict[str, str]] = {}
    checked: dict[str, dict[str, str | None]] = {}
    for var in ("TMPDIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
        val = os.environ.get(var)
        if not val:
            continue
        fs = _get_mount_fstype(val)
        checked[var] = {"path": val, "fstype": fs}
        if fs and (fs.lower() in network_fs or "cpfs" in fs.lower() or "nfs" in fs.lower()):
            bad[var] = {"path": val, "fstype": fs}
    if bad:
        return ProbeResult(
            kb_id=entry["id"], suite="static", kind="static", verdict=VERDICT_PRESENT,
            elapsed_ms=timer.elapsed_ms,
            detail=f"Cache/temp env vars point to shared network FS (Errno 116 risk): {sorted(bad.keys())}.",
            evidence={"bad": bad, "checked": checked},
        )
    return ProbeResult(
        kb_id=entry["id"], suite="static", kind="static", verdict=VERDICT_ABSENT,
        elapsed_ms=timer.elapsed_ms,
        detail="No configured TMPDIR/TRITON_CACHE_DIR/TORCHINDUCTOR_CACHE_DIR sits on CPFS/NFS.",
        evidence={"checked": checked},
    )


@register_probe("micro_ppu_meminfo_quirk")
def probe_ppu_meminfo_quirk(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    timer = Timer()
    if not _has_ppu_host():
        return ProbeResult(
            kb_id=entry["id"], suite="runtime", kind="micro", verdict=VERDICT_SKIPPED,
            elapsed_ms=timer.elapsed_ms, detail="Not a PPU host (PPU_SDK/ppu-smi/hgcc absent).",
        )
    snippet = (
        "import json, torch\n"
        "if not torch.cuda.is_available(): print(json.dumps({'skip': 'no_cuda'})); raise SystemExit(0)\n"
        "name = torch.cuda.get_device_name(0)\n"
        "free, total = torch.cuda.mem_get_info(0)\n"
        "print(json.dumps({'name': name, 'free': int(free), 'total': int(total), 'delta_mib': round((free - total) / 1048576.0, 2)}))\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return ProbeResult(kb_id=entry["id"], suite="runtime", kind="micro", verdict=VERDICT_INCONCLUSIVE, elapsed_ms=timer.elapsed_ms, detail="Timed out querying mem_get_info.")
    if proc.returncode != 0 or not proc.stdout.strip():
        return ProbeResult(kb_id=entry["id"], suite="runtime", kind="micro", verdict=VERDICT_SKIPPED, elapsed_ms=timer.elapsed_ms, detail="PyTorch CUDA/PPU runtime unavailable.")
    import json
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    if info.get("skip"):
        return ProbeResult(kb_id=entry["id"], suite="runtime", kind="micro", verdict=VERDICT_SKIPPED, elapsed_ms=timer.elapsed_ms, detail="No PPU/CUDA device available.")
    verdict = VERDICT_PRESENT if info["free"] > info["total"] else VERDICT_ABSENT
    return ProbeResult(
        kb_id=entry["id"], suite="runtime", kind="micro", verdict=verdict,
        elapsed_ms=timer.elapsed_ms,
        detail=f"{info['name']}: free-total = {info['delta_mib']:+.2f} MiB.",
        evidence=info,
    )


@register_probe("micro_ppu_batch_drift")
def probe_ppu_batch_drift(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    timer = Timer()
    if not _has_ppu_host():
        return ProbeResult(
            kb_id=entry["id"], suite="runtime", kind="micro", verdict=VERDICT_SKIPPED,
            elapsed_ms=timer.elapsed_ms, detail="Not a PPU host (PPU_SDK/ppu-smi/hgcc absent).",
        )
    snippet = (
        "import json, torch\n"
        "if not torch.cuda.is_available(): print(json.dumps({'skip': 'no_cuda'})); raise SystemExit(0)\n"
        "torch.manual_seed(0)\n"
        "x = torch.randn(32, 4096, device='cuda', dtype=torch.bfloat16)\n"
        "w = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)\n"
        "y1 = torch.nn.functional.linear(x[:1], w)\n"
        "y32 = torch.nn.functional.linear(x, w)[:1]\n"
        "diff = float((y1 - y32).abs().max().item())\n"
        "print(json.dumps({'max_abs_diff': diff}))\n"
    )
    try:
        proc = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        return ProbeResult(kb_id=entry["id"], suite="runtime", kind="micro", verdict=VERDICT_INCONCLUSIVE, elapsed_ms=timer.elapsed_ms, detail="Timed out running BF16 batch drift probe.")
    if proc.returncode != 0 or not proc.stdout.strip():
        return ProbeResult(kb_id=entry["id"], suite="runtime", kind="micro", verdict=VERDICT_SKIPPED, elapsed_ms=timer.elapsed_ms, detail="PyTorch CUDA/PPU runtime unavailable.")
    import json
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    if info.get("skip"):
        return ProbeResult(kb_id=entry["id"], suite="runtime", kind="micro", verdict=VERDICT_SKIPPED, elapsed_ms=timer.elapsed_ms, detail="No PPU/CUDA device available.")
    verdict = VERDICT_PRESENT if info["max_abs_diff"] > 0.0 else VERDICT_ABSENT
    return ProbeResult(
        kb_id=entry["id"], suite="runtime", kind="micro", verdict=verdict,
        elapsed_ms=timer.elapsed_ms,
        detail=f"BF16 linear BS=1 vs BS=32 max_abs_diff={info['max_abs_diff']:.6f}.",
        evidence=info,
    )
