"""`cngpu bench-ab`: warm-cache interleaved A/B benchmark runner with summary statistics."""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import time
from typing import Any

from ..backends.base import HardwareBackend
from ..schema import EXIT_ENV_FAIL, EXIT_ERROR, EXIT_OK, EXIT_TIMEOUT, AgentResponse, Timer, truncate_text
from .run import DEFAULT_LEASE_DIR, GPULease, _terminate_process_group


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _summarize_series(vals: list[float]) -> dict[str, float]:
    return {
        "n": len(vals),
        "median": round(statistics.median(vals), 4),
        "mean": round(statistics.fmean(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "p95": round(_percentile(vals, 95.0), 4),
        "stdev": round(statistics.stdev(vals), 4) if len(vals) >= 2 else 0.0,
    }


def _run_once(
    cmd: list[str],
    env: dict[str, str],
    timeout_s: float,
    metric_re: re.Pattern[str] | None,
) -> tuple[float, float, str, str]:
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _terminate_process_group(proc, grace_s=5.0)
        try:
            proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
        raise TimeoutError(f"Benchmark command exceeded {timeout_s}s and process group was reaped: {' '.join(cmd)}")
    finally:
        _terminate_process_group(proc, grace_s=2.0)

    wall_s = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Benchmark command exited {proc.returncode}: {' '.join(cmd)}\n"
            f"stderr: {truncate_text(stderr or stdout, 800)}"
        )
    if metric_re is None:
        return wall_s, wall_s, stdout, stderr
    combined = (stdout or "") + "\n" + (stderr or "")
    matches = metric_re.findall(combined)
    if not matches:
        raise RuntimeError(
            f"Metric regex {metric_re.pattern!r} did not match output of: {' '.join(cmd)}\n"
            f"output tail: {truncate_text(combined, 600)}"
        )
    raw = matches[-1]
    if isinstance(raw, tuple):
        raw = raw[0]
    return float(raw), wall_s, stdout, stderr


def run_bench_ab(
    backend: HardwareBackend,
    baseline_cmd: str,
    candidate_cmd: str,
    *,
    warmup: int = 1,
    iters: int = 5,
    timeout_s: float = 300.0,
    metric_regex: str | None = None,
    higher_is_better: bool = False,
    gpu_ids: list[int] | None = None,
    allow_busy: bool = False,
    lease_dir: Path = DEFAULT_LEASE_DIR,
) -> AgentResponse:
    timer = Timer()
    if iters < 1 or warmup < 0:
        return AgentResponse(
            command="bench-ab",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary="iters must be >= 1 and warmup must be >= 0.",
        )

    cmd_a = shlex.split(baseline_cmd)
    cmd_b = shlex.split(candidate_cmd)
    if not cmd_a or not cmd_b:
        return AgentResponse(
            command="bench-ab",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary="Both --baseline and --candidate commands must be non-empty.",
        )
    try:
        metric_re = re.compile(metric_regex) if metric_regex else None
    except re.error as exc:
        return AgentResponse(
            command="bench-ab",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=f"Invalid --metric-regex: {exc}",
        )

    env = os.environ.copy()
    lease = GPULease(lease_dir=lease_dir)
    leased_gpus: list[int] = []

    vals_a: list[float] = []
    vals_b: list[float] = []
    walls_a: list[float] = []
    walls_b: list[float] = []

    try:
        if gpu_ids is not None:
            if not gpu_ids:
                return AgentResponse(
                    command="bench-ab",
                    backend=backend.name,
                    status="fail",
                    exit_code=EXIT_ENV_FAIL,
                    elapsed_ms=timer.elapsed_ms,
                    summary="Explicit --gpu-ids must contain at least one GPU index.",
                )
            live_gpus = backend.list_gpus()
            if not live_gpus:
                return AgentResponse(
                    command="bench-ab",
                    backend=backend.name,
                    status="fail",
                    exit_code=EXIT_ENV_FAIL,
                    elapsed_ms=timer.elapsed_ms,
                    summary=f"Cannot lease explicit GPU(s) {gpu_ids}: no GPUs detected on host.",
                )
            by_id = {g.index: g for g in live_gpus}
            missing = [gid for gid in gpu_ids if gid not in by_id]
            if missing:
                return AgentResponse(
                    command="bench-ab",
                    backend=backend.name,
                    status="fail",
                    exit_code=EXIT_ENV_FAIL,
                    elapsed_ms=timer.elapsed_ms,
                    summary=f"Requested GPU id(s) not present on host: {missing}",
                )
            if not allow_busy:
                busy = [gid for gid in gpu_ids if not by_id[gid].is_idle]
                if busy:
                    return AgentResponse(
                        command="bench-ab",
                        backend=backend.name,
                        status="fail",
                        exit_code=EXIT_ENV_FAIL,
                        elapsed_ms=timer.elapsed_ms,
                        summary=f"Requested GPU(s) are busy: {busy} (pass --allow-busy to override).",
                    )
            try:
                leased_gpus = lease.acquire(gpu_ids, count=len(gpu_ids), explicit=True, tag="bench-ab")
            except RuntimeError as exc:
                return AgentResponse(
                    command="bench-ab",
                    backend=backend.name,
                    status="fail",
                    exit_code=EXIT_ENV_FAIL,
                    elapsed_ms=timer.elapsed_ms,
                    summary=str(exc),
                )
            env[backend.visible_devices_env] = ",".join(str(g) for g in leased_gpus)

        for _ in range(warmup):
            _run_once(cmd_a, env, timeout_s, metric_re)
            _run_once(cmd_b, env, timeout_s, metric_re)
        # Interleave A, B, B, A ... to neutralize thermal drift on S5000.
        for idx in range(iters):
            if idx % 2 == 0:
                va, wa, _, _ = _run_once(cmd_a, env, timeout_s, metric_re)
                vb, wb, _, _ = _run_once(cmd_b, env, timeout_s, metric_re)
            else:
                vb, wb, _, _ = _run_once(cmd_b, env, timeout_s, metric_re)
                va, wa, _, _ = _run_once(cmd_a, env, timeout_s, metric_re)
            vals_a.append(va)
            vals_b.append(vb)
            walls_a.append(wa)
            walls_b.append(wb)
    except TimeoutError as exc:
        return AgentResponse(
            command="bench-ab",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_TIMEOUT,
            elapsed_ms=timer.elapsed_ms,
            summary=str(exc),
        )
    except RuntimeError as exc:
        rc = EXIT_ENV_FAIL if "GPU lease unavailable" in str(exc) else EXIT_ERROR
        return AgentResponse(
            command="bench-ab",
            backend=backend.name,
            status="fail",
            exit_code=rc,
            elapsed_ms=timer.elapsed_ms,
            summary=str(exc),
        )
    except Exception as exc:
        return AgentResponse(
            command="bench-ab",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=str(exc),
        )
    finally:
        lease.release()

    stat_a = _summarize_series(vals_a)
    stat_b = _summarize_series(vals_b)
    med_a = stat_a["median"]
    med_b = stat_b["median"]

    if higher_is_better:
        speedup = (med_b / med_a) if med_a > 0 else 0.0
    else:
        speedup = (med_a / med_b) if med_b > 0 else 0.0
    pct_delta = (speedup - 1.0) * 100.0
    verdict = "faster" if speedup > 1.02 else ("slower" if speedup < 0.98 else "parity")

    unit = "metric" if metric_re else "seconds"
    summary = (
        f"Interleaved A/B ({iters} iters, {warmup} warmup, {unit}): "
        f"baseline median={med_a}, candidate median={med_b}, "
        f"speedup={speedup:.3f}x ({pct_delta:+.1f}%, {verdict})."
    )
    return AgentResponse(
        command="bench-ab",
        backend=backend.name,
        status="ok",
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=summary,
        facts={
            "mode": "metric_regex" if metric_re else "wall_seconds",
            "higher_is_better": higher_is_better,
            "warmup": warmup,
            "iters": iters,
            "baseline": {"cmd": baseline_cmd, "samples": [round(v, 4) for v in vals_a], "stats": stat_a},
            "candidate": {"cmd": candidate_cmd, "samples": [round(v, 4) for v in vals_b], "stats": stat_b},
            "speedup": round(speedup, 4),
            "pct_change": round(pct_delta, 2),
            "verdict": verdict,
        },
    )


def format_bench_ab_human(resp: AgentResponse) -> str:
    f = resp.facts
    if not f:
        return f"[cngpu bench-ab] status={resp.status}: {resp.summary}"
    sa = f["baseline"]["stats"]
    sb = f["candidate"]["stats"]
    return "\n".join([
        f"[cngpu bench-ab] {resp.summary}",
        f"  Baseline : median={sa['median']} mean={sa['mean']} p95={sa['p95']} stdev={sa['stdev']}",
        f"  Candidate: median={sb['median']} mean={sb['mean']} p95={sb['p95']} stdev={sb['stdev']}",
    ])
