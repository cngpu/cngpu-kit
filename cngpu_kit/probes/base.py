"""Core probe contract, 4-state verdict definitions, registry, and environment coordinates."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as pkg_version
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
from typing import Any, Callable

VERDICT_PRESENT = "present"
VERDICT_ABSENT = "absent"
VERDICT_SKIPPED = "skipped"
VERDICT_INCONCLUSIVE = "inconclusive"
VALID_VERDICTS = frozenset({VERDICT_PRESENT, VERDICT_ABSENT, VERDICT_SKIPPED, VERDICT_INCONCLUSIVE})


@dataclass
class ProbeResult:
    kb_id: str
    suite: str
    kind: str  # "static" | "micro" | "none"
    verdict: str  # STRICT 4-state: present | absent | skipped | inconclusive
    elapsed_ms: float
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.verdict not in VALID_VERDICTS:
            raise ValueError(f"Invalid probe verdict {self.verdict!r}; must be one of {sorted(VALID_VERDICTS)}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["elapsed_ms"] = round(self.elapsed_ms, 2)
        return d


ProbeFn = Callable[[dict[str, Any], float], ProbeResult]
_REGISTRY: dict[str, ProbeFn] = {}


def register_probe(impl_name: str) -> Callable[[ProbeFn], ProbeFn]:
    def _decorator(fn: ProbeFn) -> ProbeFn:
        _REGISTRY[impl_name] = fn
        return fn
    return _decorator


def _ensure_loaded() -> None:
    for mod in ("static_probes", "mcc_probes", "runtime_probes", "ppu_probes"):
        try:
            __import__(f"{__package__}.{mod}", fromlist=["*"])
        except ImportError:
            pass


def get_probe(impl_name: str | None) -> ProbeFn | None:
    if not impl_name:
        return None
    _ensure_loaded()
    return _REGISTRY.get(impl_name)


def list_registered_probes() -> list[str]:
    _ensure_loaded()
    return sorted(_REGISTRY.keys())


def _safe_run(args: list[str], timeout: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        out = (proc.stdout or proc.stderr or "").strip()
        return out if proc.returncode == 0 and out else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _safe_pkg(name: str) -> str | None:
    try:
        return pkg_version(name)
    except PackageNotFoundError:
        return None


def collect_environment() -> dict[str, Any]:
    """Capture complete host/driver/SDK/package version coordinates for cross-version matrix diffing."""
    musa_home = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    mcc = shutil.which("mcc") or (str(musa_home / "bin" / "mcc") if (musa_home / "bin" / "mcc").is_file() else None)
    mcc_ver_raw = _safe_run([mcc, "--version"]) if mcc else None
    mcc_ver = mcc_ver_raw.splitlines()[0] if mcc_ver_raw else None

    gmi_ver_raw = _safe_run(["mthreads-gmi", "--version"])
    gmi_ver = gmi_ver_raw.splitlines()[0] if gmi_ver_raw else None

    driver_ver = None
    mtgpu_ver_file = Path("/sys/module/mtgpu/version")
    if mtgpu_ver_file.is_file():
        try:
            driver_ver = mtgpu_ver_file.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            pass
    if not driver_ver:
        gmi_q = _safe_run(["mthreads-gmi", "-q"], timeout=5.0)
        if gmi_q:
            for line in gmi_q.splitlines():
                if "driver version" in line.lower() and ":" in line:
                    driver_ver = line.split(":", 1)[1].strip()
                    break
    if not driver_ver and gmi_ver_raw:
        for line in gmi_ver_raw.splitlines():
            if "driver" in line.lower():
                driver_ver = line.strip()
                break

    mtgpu_srcver = None
    srcver_file = Path("/sys/module/mtgpu/srcversion")
    if srcver_file.is_file():
        try:
            mtgpu_srcver = srcver_file.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            pass

    musa_sdk_ver = None
    for cand in (musa_home / "version.json", musa_home / "version.txt"):
        if cand.is_file():
            try:
                txt = cand.read_text(encoding="utf-8", errors="ignore").strip()
                if cand.suffix == ".json":
                    musa_sdk_ver = json.loads(txt)
                else:
                    musa_sdk_ver = txt.splitlines()[0] if txt else None
                break
            except Exception:
                pass

    gpu_model = None
    gpu_count = 0
    gmi_gpus = _safe_run(["mthreads-gmi", "--query-gpu=index,name", "--format=csv,noheader"])
    if gmi_gpus:
        lines = [ln.strip() for ln in gmi_gpus.splitlines() if ln.strip()]
        gpu_count = len(lines)
        if lines and "," in lines[0]:
            gpu_model = lines[0].split(",", 1)[1].strip()

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": socket.gethostname(),
        "kernel": platform.release(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "gpu_model": gpu_model,
        "gpu_arch": "mp_31" if gpu_count > 0 else None,
        "gpu_count": gpu_count,
        "driver_version": driver_ver,
        "mtgpu_srcversion": mtgpu_srcver,
        "mthreads_gmi_version": gmi_ver,
        "musa_sdk_version": musa_sdk_ver,
        "mcc_version": mcc_ver,
        "packages": {
            "torch": _safe_pkg("torch"),
            "torch_musa": _safe_pkg("torch-musa"),
            "vllm": _safe_pkg("vllm"),
            "vllm_musa": _safe_pkg("vllm-musa"),
            "sglang": _safe_pkg("sglang"),
            "warp_lang": _safe_pkg("warp-lang"),
            "s5000_infer_opt": _safe_pkg("s5000-infer-opt"),
        },
    }
