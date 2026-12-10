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


def _collect_ppu_environment() -> dict[str, Any]:
    """Capture Alibaba T-Head Zhenwu PPU version coordinates."""
    import re

    sdk_root = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    ppu_smi = shutil.which("ppu-smi") or (
        str(sdk_root / "ppu-smi" / "bin" / "ppu-smi")
        if (sdk_root / "ppu-smi" / "bin" / "ppu-smi").is_file()
        else None
    )
    driver_ver = None
    hggc_ver = None
    sdk_ver = None
    gpu_model = None
    gpu_arch = None
    gpu_count = 0
    ppu_smi_ver = None

    if ppu_smi:
        smi_q = _safe_run([ppu_smi, "-q"], timeout=6.0)
        if smi_q:
            for line in smi_q.splitlines():
                s = line.strip()
                if ":" not in s:
                    continue
                k, v = [p.strip() for p in s.split(":", 1)]
                kl = k.lower()
                if kl == "driver version" and not driver_ver:
                    driver_ver = v
                elif kl == "hggc version" and not hggc_ver:
                    hggc_ver = v
                elif kl == "sdk version" and not sdk_ver:
                    sdk_ver = v
                elif kl == "attached ppus":
                    m = re.search(r"\d+", v)
                    if m:
                        gpu_count = int(m.group(0))
                elif kl == "product name" and not gpu_model:
                    gpu_model = v
                elif kl == "product architecture" and not gpu_arch:
                    gpu_arch = f"ppu_10 ({v})"
        smi_v = _safe_run([ppu_smi, "-v"], timeout=4.0)
        if smi_v:
            ppu_smi_ver = smi_v.splitlines()[0].strip()

    if not sdk_ver and (sdk_root / "release.yaml").is_file():
        try:
            txt = (sdk_root / "release.yaml").read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"version\s*:\s*([^\s]+)", txt)
            sdk_ver = m.group(1) if m else txt.strip()
        except OSError:
            pass

    clang_bin = str(sdk_root / "bin" / "clang++") if (sdk_root / "bin" / "clang++").is_file() else None
    clang_ver_raw = _safe_run([clang_bin, "--version"]) if clang_bin else None
    clang_ver = clang_ver_raw.splitlines()[0] if clang_ver_raw else None

    nvcc_bin = shutil.which("nvcc") or (
        str(sdk_root / "CUDA_SDK" / "bin" / "nvcc")
        if (sdk_root / "CUDA_SDK" / "bin" / "nvcc").is_file()
        else None
    )
    nvcc_ver_raw = _safe_run([nvcc_bin, "--version"]) if nvcc_bin else None
    nvcc_ver = None
    if nvcc_ver_raw:
        m = re.search(r"release\s+([\d.]+)", nvcc_ver_raw)
        nvcc_ver = m.group(1) if m else nvcc_ver_raw.splitlines()[-1].strip()

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hostname": socket.gethostname(),
        "kernel": platform.release(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "gpu_model": gpu_model,
        "gpu_arch": gpu_arch or ("ppu_10" if gpu_count > 0 else None),
        "gpu_count": gpu_count,
        "driver_version": driver_ver,
        "ppu_sdk_version": sdk_ver,
        "hggc_version": hggc_ver,
        "ppu_clang_version": clang_ver,
        "nvcc_version": nvcc_ver,
        "ppu_smi_version": ppu_smi_ver,
        "packages": {
            "torch": _safe_pkg("torch"),
            "vllm": _safe_pkg("vllm"),
            "vllm_sail": _safe_pkg("vllm-sail"),
            "sglang": _safe_pkg("sglang"),
            "triton": _safe_pkg("triton"),
            "ppu_opt": _safe_pkg("zw810e-infra") or _safe_pkg("ppu-opt"),
        },
    }


def collect_environment(card_id: str | None = None) -> dict[str, Any]:
    """Capture complete host/driver/SDK/package version coordinates for cross-version matrix diffing."""
    norm_card = (card_id or "").strip().lower().replace("-", "_")
    if norm_card == "thead_zhenwu_810e" or (
        not norm_card
        and shutil.which("mthreads-gmi") is None
        and (Path("/usr/local/PPU_SDK").is_dir() or shutil.which("ppu-smi") is not None)
    ):
        return _collect_ppu_environment()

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
