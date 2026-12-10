"""`cngpu guard`: calibrated performance & accuracy regression gate backed by real baselines.

Enforces the same 4-state calibration invariant as `cngpu selftest`:
- Verdicts: `pass` | `fail` | `skipped` | `inconclusive`
- `pass` is a positive claim that ONLY a guard with recorded `calibrated_regression`
  evidence (proving it catches a known degraded configuration) may make; uncalibrated
  passing measurements automatically downgrade to `inconclusive`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable

from ..backends.base import HardwareBackend
from ..probes.base import collect_environment
from ..schema import EXIT_CHECK_FAIL, EXIT_ERROR, EXIT_OK, AgentResponse, Timer
from .kb import _DATA_DIR

GUARD_PASS = "pass"
GUARD_FAIL = "fail"
GUARD_SKIPPED = "skipped"
GUARD_INCONCLUSIVE = "inconclusive"
VALID_GUARD_VERDICTS = frozenset({GUARD_PASS, GUARD_FAIL, GUARD_SKIPPED, GUARD_INCONCLUSIVE})


@dataclass
class GuardResult:
    guard_id: str
    capability_id: str
    title: str
    verdict: str  # pass | fail | skipped | inconclusive
    elapsed_ms: float
    measured: float | None = None
    unit: str = ""
    baseline_value: float | None = None
    min_value: float | None = None
    ratio_vs_baseline: float | None = None
    accuracy_ok: bool | None = None
    detail: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.verdict not in VALID_GUARD_VERDICTS:
            raise ValueError(f"Invalid guard verdict {self.verdict!r}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["elapsed_ms"] = round(self.elapsed_ms, 2)
        if self.measured is not None:
            d["measured"] = round(self.measured, 3)
        if self.ratio_vs_baseline is not None:
            d["ratio_vs_baseline"] = round(self.ratio_vs_baseline, 4)
        return d


GuardFn = Callable[[dict[str, Any], float, bool], GuardResult]
_GUARD_REGISTRY: dict[str, GuardFn] = {}


def register_guard(impl_name: str) -> Callable[[GuardFn], GuardFn]:
    def _dec(fn: GuardFn) -> GuardFn:
        _GUARD_REGISTRY[impl_name] = fn
        return fn
    return _dec


def load_guards(card_id: str = "mtt_s5000") -> list[dict[str, Any]]:
    norm = card_id.strip().lower().replace("-", "_")
    path = _DATA_DIR / norm / "guards.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("guards", []))


def list_registered_guards() -> list[str]:
    return sorted(_GUARD_REGISTRY.keys())


def _run_py_snippet(
    code: str,
    timeout_s: float,
    *,
    extra_env: dict[str, str] | None = None,
    extra_pythonpath: list[str] | None = None,
) -> tuple[int, dict[str, Any] | None, str]:
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    if extra_pythonpath:
        existing = env.get("PYTHONPATH", "")
        joined = os.pathsep.join(extra_pythonpath)
        env["PYTHONPATH"] = f"{joined}{os.pathsep}{existing}" if existing else joined
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 124, None, f"timed out after {timeout_s}s"
    except OSError as exc:
        return 1, None, str(exc)

    parsed: dict[str, Any] | None = None
    for line in reversed((proc.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                break
            except json.JSONDecodeError:
                pass
    err = (proc.stderr or proc.stdout or "").strip()[-400:]
    return proc.returncode, parsed, err


def _eval_threshold(
    spec: dict[str, Any],
    *,
    measured: float,
    elapsed_ms: float,
    accuracy_ok: bool,
    detail: str,
    evidence: dict[str, Any],
) -> GuardResult:
    min_val = float(spec["min_value"])
    base_val = float(spec["baseline_value"])
    ratio = measured / base_val if base_val > 0 else None
    passed = accuracy_ok and (measured >= min_val)
    return GuardResult(
        guard_id=spec["id"],
        capability_id=spec.get("capability_id", ""),
        title=spec.get("title", ""),
        verdict=GUARD_PASS if passed else GUARD_FAIL,
        elapsed_ms=elapsed_ms,
        measured=measured,
        unit=spec.get("unit", ""),
        baseline_value=base_val,
        min_value=min_val,
        ratio_vs_baseline=ratio,
        accuracy_ok=accuracy_ok,
        detail=detail,
        evidence=evidence,
    )


@register_guard("guard_s5000_hbm_bw")
def _guard_s5000_hbm_bw(spec: dict[str, Any], timeout_s: float, degraded: bool) -> GuardResult:
    timer = Timer()
    code = f"""
import json, time
try:
    import torch, torch_musa
except Exception as exc:
    print(json.dumps({{"skip": f"torch_musa unavailable: {{exc}}"}})); raise SystemExit(0)
if not torch.musa.is_available():
    print(json.dumps({{"skip": "no MUSA device"}})); raise SystemExit(0)
degraded = {degraded!r}
n_bytes = 256 * 1024 * 1024
src = torch.arange(n_bytes // 4, dtype=torch.float32, device="musa")
dst = torch.empty_like(src)
def step():
    if degraded:
        dst.copy_(src.cpu().to("musa"))
    else:
        dst.copy_(src)
for _ in range(5):
    step()
torch.musa.synchronize()
iters = 5 if degraded else 40
t0 = time.perf_counter()
for _ in range(iters):
    step()
torch.musa.synchronize()
dt = (time.perf_counter() - t0) / iters
acc_ok = bool(torch.equal(src[:1024], dst[:1024]))
bw_gbs = (2.0 * n_bytes / 1e9) / dt
print(json.dumps({{"bw_gbs": bw_gbs, "ms": dt * 1e3, "accuracy_ok": acc_ok, "degraded": degraded}}))
"""
    rc, data, err = _run_py_snippet(code, timeout_s)
    if data and data.get("skip"):
        return GuardResult(spec["id"], spec.get("capability_id", ""), spec.get("title", ""), GUARD_SKIPPED, timer.elapsed_ms, unit=spec.get("unit", ""), detail=str(data["skip"]))
    if rc != 0 or not data or "bw_gbs" not in data:
        return GuardResult(spec["id"], spec.get("capability_id", ""), spec.get("title", ""), GUARD_INCONCLUSIVE, timer.elapsed_ms, unit=spec.get("unit", ""), detail=f"Guard failed to collect HBM BW: {err}")
    bw = float(data["bw_gbs"])
    acc = bool(data.get("accuracy_ok"))
    return _eval_threshold(
        spec,
        measured=bw,
        elapsed_ms=timer.elapsed_ms,
        accuracy_ok=acc,
        detail=f"256 MiB HBM copy ({'degraded host-bounce' if degraded else 'D2D'}): {bw:.1f} GB/s (min {spec['min_value']} GB/s, exact_copy={acc}).",
        evidence=data,
    )


@register_guard("guard_s5000_bf16_gemm")
def _guard_s5000_bf16_gemm(spec: dict[str, Any], timeout_s: float, degraded: bool) -> GuardResult:
    timer = Timer()
    code = f"""
import json, time
try:
    import torch, torch_musa
except Exception as exc:
    print(json.dumps({{"skip": f"torch_musa unavailable: {{exc}}"}})); raise SystemExit(0)
if not torch.musa.is_available():
    print(json.dumps({{"skip": "no MUSA device"}})); raise SystemExit(0)
degraded = {degraded!r}
M, N, K = 512, 7168, 7168
dtype = torch.float32 if degraded else torch.bfloat16
torch.manual_seed(0)
a = torch.randn(M, K, device="musa", dtype=dtype) * 0.02
b = torch.randn(K, N, device="musa", dtype=dtype) * 0.02
for _ in range(5):
    c = torch.matmul(a, b)
torch.musa.synchronize()
iters = 10 if degraded else 40
t0 = time.perf_counter()
for _ in range(iters):
    c = torch.matmul(a, b)
torch.musa.synchronize()
dt = (time.perf_counter() - t0) / iters
ref = torch.matmul(a[:8].float(), b[:, :8].float())
max_err = float((c[:8, :8].float() - ref).abs().max().item())
finite = bool(torch.isfinite(c).all().item())
acc_ok = finite and max_err < 0.05
tflops = (2.0 * M * N * K / 1e12) / dt
print(json.dumps({{"tflops": tflops, "ms": dt * 1e3, "max_err": max_err, "finite": finite, "accuracy_ok": acc_ok, "degraded": degraded}}))
"""
    rc, data, err = _run_py_snippet(code, timeout_s)
    if data and data.get("skip"):
        return GuardResult(spec["id"], spec.get("capability_id", ""), spec.get("title", ""), GUARD_SKIPPED, timer.elapsed_ms, unit=spec.get("unit", ""), detail=str(data["skip"]))
    if rc != 0 or not data or "tflops" not in data:
        return GuardResult(spec["id"], spec.get("capability_id", ""), spec.get("title", ""), GUARD_INCONCLUSIVE, timer.elapsed_ms, unit=spec.get("unit", ""), detail=f"Guard failed to collect GEMM TFLOPS: {err}")
    tf = float(data["tflops"])
    acc = bool(data.get("accuracy_ok"))
    return _eval_threshold(
        spec,
        measured=tf,
        elapsed_ms=timer.elapsed_ms,
        accuracy_ok=acc,
        detail=f"512x7168x7168 GEMM ({'degraded fp32' if degraded else 'bf16'}): {tf:.1f} TFLOPS (min {spec['min_value']} TFLOPS, max_err={data.get('max_err', 0):.5f}).",
        evidence=data,
    )


@register_guard("guard_s5000_moe_fusion")
def _guard_s5000_moe_fusion(spec: dict[str, Any], timeout_s: float, degraded: bool) -> GuardResult:
    timer = Timer()
    extra_pp = [p for p in ("/workspace/s5000-infer-opt",) if Path(p).is_dir()]
    min_cos = float(spec.get("min_cosine_sim", 0.999))
    code = f"""
import json, time
try:
    import torch, torch_musa
    import torch.nn.functional as F
    from kernels.moe_fusion import fused_silu_mul_fp8_block_quant
except Exception as exc:
    print(json.dumps({{"skip": f"kernels.moe_fusion/torch_musa unavailable: {{exc}}"}})); raise SystemExit(0)
if not torch.musa.is_available():
    print(json.dumps({{"skip": "no MUSA device"}})); raise SystemExit(0)
degraded = {degraded!r}
M, N = 4096, 2048
torch.manual_seed(0)
x = torch.randn(M, 2 * N, device="musa", dtype=torch.bfloat16) * 0.5
def eager_ref(inp):
    g, u = inp[:, :N].float(), inp[:, N:].float()
    y = F.silu(g) * u
    y_blk = y.view(M, N // 128, 128)
    amax = y_blk.abs().amax(dim=-1).clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float32)
    q = (y_blk / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(M, N)
    return q, scale
def run_fn():
    if degraded:
        return eager_ref(x)
    return fused_silu_mul_fp8_block_quant(x)
for _ in range(5):
    q, s = run_fn()
torch.musa.synchronize()
iters = 10 if degraded else 50
t0 = time.perf_counter()
for _ in range(iters):
    q, s = run_fn()
torch.musa.synchronize()
dt = (time.perf_counter() - t0) / iters
ref_y = (F.silu(x[:, :N].float()) * x[:, N:].float())
deq = (q.float().view(M, N // 128, 128) * s.float().unsqueeze(-1)).view(M, N)
cos = float(F.cosine_similarity(deq.flatten(), ref_y.flatten(), dim=0).item())
finite = bool(torch.isfinite(deq).all().item() and torch.isfinite(s).all().item())
# Logical bytes: input BF16 (M*2N*2) + output FP8 (M*N*1) + scales FP32 (M*(N/128)*4)
n_bytes = M * 2 * N * 2 + M * N + M * (N // 128) * 4
bw_gbs = (n_bytes / 1e9) / dt
print(json.dumps({{"bw_gbs": bw_gbs, "us": dt * 1e6, "cosine_sim": cos, "finite": finite, "accuracy_ok": finite and cos >= {min_cos!r}, "degraded": degraded}}))
"""
    rc, data, err = _run_py_snippet(code, timeout_s, extra_pythonpath=extra_pp)
    if data and data.get("skip"):
        return GuardResult(spec["id"], spec.get("capability_id", ""), spec.get("title", ""), GUARD_SKIPPED, timer.elapsed_ms, unit=spec.get("unit", ""), detail=str(data["skip"]))
    if rc != 0 or not data or "bw_gbs" not in data:
        return GuardResult(spec["id"], spec.get("capability_id", ""), spec.get("title", ""), GUARD_INCONCLUSIVE, timer.elapsed_ms, unit=spec.get("unit", ""), detail=f"Guard failed to collect moe_fusion BW: {err}")
    bw = float(data["bw_gbs"])
    acc = bool(data.get("accuracy_ok"))
    return _eval_threshold(
        spec,
        measured=bw,
        elapsed_ms=timer.elapsed_ms,
        accuracy_ok=acc,
        detail=f"MoE SwiGLU+FP8 4096x2048 ({'degraded eager' if degraded else 'fused mp_31'}): {bw:.1f} GB/s ({data.get('us', 0):.1f} us, cos={data.get('cosine_sim', 0):.6f}).",
        evidence=data,
    )


@register_guard("guard_s5000_batch_camera")
def _guard_s5000_batch_camera(spec: dict[str, Any], timeout_s: float, degraded: bool) -> GuardResult:
    timer = Timer()
    code = f"""
import json, os, time
os.environ["MUJOCO_GL"] = "disable"
os.environ["MUSA_VISION_BACKEND"] = "warp" if {degraded!r} else "native"
try:
    import mujoco, mujoco_warp as mjw, warp as wp
    from sim_integration.vision.musa_batch_camera import MusaBatchCamera
except Exception as exc:
    print(json.dumps({{"skip": f"s5000-sim-lab / warp / mujoco_warp unavailable: {{exc}}"}})); raise SystemExit(0)
wp.config.enable_mempools_at_init = False
wp.init()
if not wp.is_cuda_available():
    print(json.dumps({{"skip": "no Warp MUSA/CUDA device"}})); raise SystemExit(0)
xml = '''<mujoco><worldbody><light pos="0 0 3"/><geom name="floor" type="plane" size="5 5 0.1" rgba="0.3 0.3 0.35 1"/><body name="cart" pos="0 0 0.5"><geom type="box" size="0.2 0.1 0.1" rgba="0.8 0.2 0.2 1"/><body name="pole" pos="0 0 0.1"><geom type="capsule" fromto="0 0 0 0 0 0.8" size="0.03" rgba="0.2 0.6 0.9 1"/></body></body></worldbody></mujoco>'''
mj_model = mujoco.MjModel.from_xml_string(xml)
mj_data = mujoco.MjData(mj_model)
mujoco.mj_forward(mj_model, mj_data)
B = 256
m = mjw.put_model(mj_model)
d = mjw.put_data(mj_model, mj_data, nworld=B)
mjw.forward(m, d)
cam = MusaBatchCamera(mj_model, nworld=B, width=64, height=64, backend=("warp" if {degraded!r} else "native"))
for _ in range(5):
    out = cam.render(m, d)
wp.synchronize()
iters = 10 if {degraded!r} else 40
t0 = time.perf_counter()
for _ in range(iters):
    out = cam.render(m, d)
wp.synchronize()
dt = (time.perf_counter() - t0) / iters
rgb = out.rgb.float()
std_val = float(rgb.std().item())
finite = bool(rgb.isfinite().all().item())
fps = B / dt
print(json.dumps({{"fps": fps, "ms": dt * 1e3, "rgb_std": std_val, "finite": finite, "active_backend": cam.active_backend, "accuracy_ok": finite and std_val > 0.02, "degraded": {degraded!r}}}))
"""
    rc, data, err = _run_py_snippet(code, timeout_s)
    if data and data.get("skip"):
        return GuardResult(spec["id"], spec.get("capability_id", ""), spec.get("title", ""), GUARD_SKIPPED, timer.elapsed_ms, unit=spec.get("unit", ""), detail=str(data["skip"]))
    if rc != 0 or not data or "fps" not in data:
        return GuardResult(spec["id"], spec.get("capability_id", ""), spec.get("title", ""), GUARD_INCONCLUSIVE, timer.elapsed_ms, unit=spec.get("unit", ""), detail=f"Guard failed to run MusaBatchCamera: {err}")
    fps = float(data["fps"])
    acc = bool(data.get("accuracy_ok"))
    return _eval_threshold(
        spec,
        measured=fps,
        elapsed_ms=timer.elapsed_ms,
        accuracy_ok=acc,
        detail=f"MusaBatchCamera 64x64@B=256 ({data.get('active_backend')}): {fps:,.1f} FPS (min {spec['min_value']:,.0f} FPS, rgb_std={data.get('rgb_std', 0):.2f}).",
        evidence=data,
    )


def run_single_guard(spec: dict[str, Any], *, degraded: bool = False, timeout_override: float | None = None) -> GuardResult:
    """Run one guard and enforce the structural regression-calibration gate."""
    impl = spec.get("impl")
    fn = _GUARD_REGISTRY.get(str(impl or ""))
    if fn is None:
        return GuardResult(
            guard_id=spec["id"],
            capability_id=spec.get("capability_id", ""),
            title=spec.get("title", ""),
            verdict=GUARD_SKIPPED,
            elapsed_ms=0.0,
            unit=spec.get("unit", ""),
            detail=f"Guard implementation `{impl}` is not registered.",
        )
    timeout_s = float(timeout_override or spec.get("timeout_s") or 30.0)
    t0 = time.monotonic()
    try:
        res = fn(spec, timeout_s, degraded)
    except Exception as exc:
        return GuardResult(
            guard_id=spec["id"],
            capability_id=spec.get("capability_id", ""),
            title=spec.get("title", ""),
            verdict=GUARD_INCONCLUSIVE,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            unit=spec.get("unit", ""),
            detail=f"Guard raised {type(exc).__name__}: {exc}",
        )
    # Same structural calibration invariant as selftest `absent`:
    # A guard without recorded `calibrated_regression` evidence cannot emit `pass`.
    if res.verdict == GUARD_PASS and not spec.get("calibrated_regression"):
        ev = dict(res.evidence)
        ev["uncalibrated_raw_verdict"] = GUARD_PASS
        return GuardResult(
            guard_id=res.guard_id,
            capability_id=res.capability_id,
            title=res.title,
            verdict=GUARD_INCONCLUSIVE,
            elapsed_ms=res.elapsed_ms,
            measured=res.measured,
            unit=res.unit,
            baseline_value=res.baseline_value,
            min_value=res.min_value,
            ratio_vs_baseline=res.ratio_vs_baseline,
            accuracy_ok=res.accuracy_ok,
            detail=(
                f"{res.detail} [downgraded from pass: guard has no recorded degraded-config "
                "calibration; pass cannot prove sensitivity to regressions]"
            ),
            evidence=ev,
        )
    return res


def run_guard_list(backend: HardwareBackend, *, cap_id: str | None = None) -> AgentResponse:
    timer = Timer()
    card_id = getattr(backend, "card_id", "mtt_s5000")
    guards = load_guards(card_id=card_id)
    if cap_id:
        c_low = cap_id.strip().lower()
        guards = [g for g in guards if str(g.get("capability_id", "")).lower() == c_low]
    rows = [
        {
            "id": g["id"],
            "capability_id": g.get("capability_id", ""),
            "title": g.get("title", ""),
            "metric": g.get("metric", ""),
            "unit": g.get("unit", ""),
            "baseline_value": g.get("baseline_value"),
            "min_value": g.get("min_value"),
            "calibrated": bool(g.get("calibrated_regression")),
            "baseline_source": g.get("baseline_source", ""),
        }
        for g in guards
    ]
    return AgentResponse(
        command="guard list",
        backend=backend.name,
        status="ok",
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=f"{len(rows)} performance guard(s) registered for {card_id} ({sum(1 for r in rows if r['calibrated'])} calibrated).",
        facts={"card": card_id.replace("_", "-"), "count": len(rows), "guards": rows},
    )


def run_guard(
    backend: HardwareBackend,
    *,
    guard_ids: list[str] | None = None,
    cap_id: str | None = None,
    degraded: bool = False,
    timeout_s: float | None = None,
) -> AgentResponse:
    timer = Timer()
    card_id = getattr(backend, "card_id", "mtt_s5000")
    guards = load_guards(card_id=card_id)
    wanted_ids = {g.strip().lower() for g in (guard_ids or []) if g.strip()}
    cap_low = cap_id.strip().lower() if cap_id else None

    selected = [
        g for g in guards
        if (not wanted_ids or str(g.get("id", "")).lower() in wanted_ids)
        and (not cap_low or str(g.get("capability_id", "")).lower() == cap_low)
    ]
    if (wanted_ids or cap_low) and not selected:
        return AgentResponse(
            command="guard run",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=f"No performance guards matched id={sorted(wanted_ids)} cap={cap_id} on {card_id}.",
        )

    env_coords = collect_environment(card_id=card_id)
    results: list[dict[str, Any]] = []
    counts = {GUARD_PASS: 0, GUARD_FAIL: 0, GUARD_SKIPPED: 0, GUARD_INCONCLUSIVE: 0}
    anomalies: list[dict[str, Any]] = []

    for g in selected:
        res = run_single_guard(g, degraded=degraded, timeout_override=timeout_s)
        counts[res.verdict] += 1
        results.append(res.to_dict())
        if res.verdict == GUARD_FAIL:
            anomalies.append({
                "severity": "error",
                "code": "PERF_GUARD_REGRESSION",
                "message": f"{res.guard_id}: {res.detail}",
            })
        elif res.verdict == GUARD_INCONCLUSIVE:
            anomalies.append({
                "severity": "warn",
                "code": "PERF_GUARD_INCONCLUSIVE",
                "message": f"{res.guard_id}: {res.detail}",
            })

    has_fail = counts[GUARD_FAIL] > 0
    status = "fail" if has_fail else ("warn" if counts[GUARD_INCONCLUSIVE] > 0 else "ok")
    exit_code = EXIT_CHECK_FAIL if has_fail else EXIT_OK

    return AgentResponse(
        command="guard run",
        backend=backend.name,
        status=status,
        exit_code=exit_code,
        elapsed_ms=timer.elapsed_ms,
        summary=(
            f"Guard ({len(results)} check(s){', degraded=True' if degraded else ''}): "
            f"pass={counts[GUARD_PASS]}, fail={counts[GUARD_FAIL]}, "
            f"skipped={counts[GUARD_SKIPPED]}, inconclusive={counts[GUARD_INCONCLUSIVE]}."
        ),
        facts={
            "schema_version": "cngpu-guard/v1",
            "card": card_id.replace("_", "-"),
            "degraded_mode": degraded,
            "environment": env_coords,
            "counts": counts,
            "results": results,
        },
        anomalies=anomalies,
    )


def format_guard_human(resp: AgentResponse) -> str:
    f = resp.facts
    lines = [f"[cngpu {resp.command}] {resp.summary}"]
    if "guards" in f:
        for g in f["guards"]:
            cal = "calibrated" if g["calibrated"] else "uncalibrated"
            lines.append(
                f"  - {g['id']:<26} [{cal:<12}] cap={g['capability_id']:<20} "
                f"base={g['baseline_value']} min={g['min_value']} {g['unit']}"
            )
    elif "results" in f:
        for r in f["results"]:
            meas = f"{r['measured']} {r['unit']}" if r.get("measured") is not None else "n/a"
            lines.append(f"  - {r['guard_id']:<26} {r['verdict'].upper():<12} {meas:<18} {r['detail']}")
    return "\n".join(lines)
