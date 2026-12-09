"""`cngpu profile`: summarize torch_musa/MUPTI traces into bounded agent JSON with S5000 bottleneck diagnosis."""
from __future__ import annotations

from collections import defaultdict
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from typing import Any

from ..backends.base import HardwareBackend
from ..schema import EXIT_ERROR, EXIT_OK, AgentResponse, Timer, truncate_text


def summarize_trace_events(events: list[dict[str, Any]], activities: list[str], top_k: int = 15) -> dict[str, Any]:
    """Summarize Chrome-format PyTorch/MUPTI profiler events into compact S5000 diagnostics."""
    durations: dict[str, list[float]] = defaultdict(list)
    eager: dict[str, list[float]] = defaultdict(list)
    graph_replays = 0
    graph_captures = 0
    p2p_copies = 0
    copy_calls = 0
    peer_launches = 0
    eager_launches: set[Any] = set()

    for event in events:
        if not isinstance(event, dict):
            continue
        name = str(event.get("name", "")).lower()
        cat = str(event.get("cat", "")).lower()
        if cat.endswith("_runtime") or cat.endswith("_driver"):
            if "graphlaunch" in name:
                graph_replays += 1
            elif "graphinstantiate" in name or "streamendcapture" in name:
                graph_captures += 1
            elif "launchkernel" in name:
                corr = event.get("args", {}).get("correlation") if isinstance(event.get("args"), dict) else None
                if corr is not None:
                    eager_launches.add(corr)
            elif "memcpypeer" in name:
                peer_launches += 1
        elif cat == "cpu_op" and name == "aten::copy_":
            copy_calls += 1

    for event in events:
        if not isinstance(event, dict):
            continue
        name = str(event.get("name", ""))
        cat = str(event.get("cat", "")).lower()
        if cat == "kernel":
            elapsed = float(event.get("dur", 0.0) or 0.0)
            durations[name].append(elapsed)
            corr = event.get("args", {}).get("correlation") if isinstance(event.get("args"), dict) else None
            if not graph_replays or (corr is not None and corr in eager_launches):
                eager[name].append(elapsed)
        elif cat == "gpu_memcpy" and any(lbl in name.lower() for lbl in ("ptop", "p2p", "peer")):
            p2p_copies += 1

    total_us = sum(sum(samples) for samples in durations.values())
    rows = [
        {
            "kernel": name,
            "calls": len(samples),
            "total_gpu_ms": round(sum(samples) / 1000.0, 3),
            "mean_gpu_us": round(sum(samples) / len(samples), 2),
            "gpu_percent": round(100.0 * sum(samples) / total_us, 2) if total_us else 0.0,
        }
        for name, samples in durations.items()
    ]
    rows.sort(key=lambda r: r["total_gpu_ms"], reverse=True)

    anomalies: list[dict[str, Any]] = []
    next_actions: list[str] = []

    short_kernels = [
        name for name, samples in eager.items()
        if len(samples) >= 100 and (sum(samples) / len(samples)) < 10.0
    ]
    if short_kernels:
        anomalies.append({
            "severity": "warn",
            "code": "EAGER_LAUNCH_CLIFF",
            "kb_id": "S5000-LLM-001",
            "message": f"{len(short_kernels)} short eager kernel(s) (<10 us mean, >=100 calls) hit S5000's 16.04 us launch cliff.",
            "kernels": short_kernels[:5],
        })
        next_actions.append("Use MUSA Graph capture (1.94 us/op) with graph budget <= 1900 (S5000_OPT_ENABLE=1) or fuse short kernels.")

    if graph_captures >= 1500:
        anomalies.append({
            "severity": "warn",
            "code": "GRAPH_CAP_APPROACHING_1900",
            "kb_id": "S5000-LLM-001",
            "message": f"Captured {graph_captures} graphs, approaching MTT S5000's ~1900 active graph limit.",
        })
        next_actions.append("Switch vLLM-MUSA to FULL_DECODE_ONLY geometric bucketing (cngpu kb show S5000-LLM-001).")

    lower_names = {name: name.lower() for name in durations}
    silu = [
        name for name, low in lower_names.items()
        if any(op in low for op in ("silu_and_mul_per_block_quant", "silu_and_mul_per_token_group_fp8_quant"))
        and "s5000" not in low and "moe_fusion" not in low
    ]
    if silu:
        anomalies.append({
            "severity": "warn",
            "code": "UNFUSED_SWIGLU_FP8_QUANT",
            "kb_id": "S5000-LLM-003",
            "message": "Detected unfused vllm::_C SwiGLU+FP8 quantization kernel (up to 28.1x slower than mp_31 fused kernel).",
            "kernels": silu[:5],
        })
        next_actions.append("Enable S5000_OPT_ENABLE=1 from cngpu/s5000-infra for bit-exact mp_31 MoE fusion kernels.")

    rms = [
        name for name, low in lower_names.items()
        if ("rms_norm" in low or "rmsnorm" in low) and "fp8" not in low and "quant" not in low
    ]
    quant = [name for name, low in lower_names.items() if "per_token_group_quant" in low]
    if rms and quant:
        anomalies.append({
            "severity": "warn",
            "code": "UNFUSED_RMSNORM_FP8_QUANT",
            "kb_id": "S5000-LLM-003",
            "message": "Separate RMSNorm and FP8 group quantization kernels detected.",
            "kernels": (rms + quant)[:5],
        })
        next_actions.append("Enable S5000_OPT_ENABLE=1 and pass_config.fuse_norm_quant for single-pass Add+RMSNorm+FP8 quant.")

    if p2p_copies or peer_launches:
        anomalies.append({
            "severity": "warn",
            "code": "SERIALIZED_P2P_COPY",
            "kb_id": "S5000-COMM-001",
            "message": f"Detected {p2p_copies} P2P memcpy / {peer_launches} peer launches ({copy_calls} aten::copy_); PyTorch P2P copy_ caps at 35.6 GB/s on S5000.",
        })
        next_actions.append("Use MCCL / MT-DeepEP / commx_musa instead of per-peer copy_ loops (321 GB/s vs 35.6 GB/s).")

    return {
        "activities": activities,
        "total_gpu_ms": round(total_us / 1000.0, 3),
        "unique_kernels": len(rows),
        "total_kernel_calls": sum(r["calls"] for r in rows),
        "graph_replays": graph_replays,
        "graph_captures": graph_captures,
        "top_kernels": rows[:top_k],
        "anomalies": anomalies,
        "next_actions": next_actions,
    }


def _profile_python_script(script_path: str, script_args: list[str], trace_out: Path | None) -> tuple[list[dict[str, Any]], list[str], str]:
    import torch

    activities = [torch.profiler.ProfilerActivity.CPU]
    labels = ["CPU"]
    for attr in ("PrivateUse1", "MUSA", "CUDA"):
        act = getattr(torch.profiler.ProfilerActivity, attr, None)
        if act is None:
            continue
        if attr == "CUDA" and not torch.cuda.is_available():
            continue
        if attr in ("PrivateUse1", "MUSA"):
            try:
                import torch_musa  # noqa: F401
                if not hasattr(torch, "musa") or not torch.musa.is_available():
                    continue
            except Exception:
                continue
        activities.append(act)
        labels.append(attr)

    old_argv = list(sys.argv)
    sys.argv = [script_path, *script_args]
    captured = io.StringIO()
    script_exit_code: int | str | None = None
    saved_fd1: int | None = None
    native_out_text = ""

    with tempfile.TemporaryFile(mode="w+b") as fd_buf:
        try:
            sys.stdout.flush()
            try:
                saved_fd1 = os.dup(1)
                os.dup2(fd_buf.fileno(), 1)
            except OSError:
                saved_fd1 = None
            with redirect_stdout(captured):
                with torch.profiler.profile(activities=activities) as prof:
                    try:
                        runpy.run_path(script_path, run_name="__main__")
                    except SystemExit as exc:
                        script_exit_code = exc.code
        finally:
            sys.argv = old_argv
            if saved_fd1 is not None:
                try:
                    sys.stdout.flush()
                except Exception:
                    pass
                os.dup2(saved_fd1, 1)
                os.close(saved_fd1)
            fd_buf.seek(0)
            native_out_text = fd_buf.read().decode("utf-8", errors="replace")

    combined_stdout = (native_out_text + captured.getvalue()).strip()
    if script_exit_code not in (None, 0):
        raise RuntimeError(f"Profiled script exited with non-zero status: {script_exit_code}")

    if trace_out is not None:
        trace_out.parent.mkdir(parents=True, exist_ok=True)
        prof.export_chrome_trace(str(trace_out))
        raw = json.loads(trace_out.read_text(encoding="utf-8"))
    else:
        with tempfile.TemporaryDirectory(prefix="cngpu-prof-") as td:
            tf = Path(td) / "trace.json"
            prof.export_chrome_trace(str(tf))
            raw = json.loads(tf.read_text(encoding="utf-8"))
    events = raw.get("traceEvents") if isinstance(raw, dict) else raw
    return (events if isinstance(events, list) else []), labels, combined_stdout


_OPT_FINDING_META = {
    "Eager Launch Cliff": ("EAGER_LAUNCH_CLIFF", "S5000-LLM-001"),
    "SwiGLU quantization fallback": ("UNFUSED_SWIGLU_FP8_QUANT", "S5000-LLM-003"),
    "Possible unfused RMSNorm and FP8 quantization": ("UNFUSED_RMSNORM_FP8_QUANT", "S5000-LLM-003"),
    "Possible serialized P2P copies": ("SERIALIZED_P2P_COPY", "S5000-COMM-001"),
}


def _count_graph_captures(events: list[dict[str, Any]]) -> int:
    count = 0
    for ev in events:
        cat = str(ev.get("cat", ""))
        name = str(ev.get("name", "")).lower()
        if (cat.endswith("_runtime") or cat.endswith("_driver")) and ("streamendcapture" in name or "graphinstantiate" in name):
            count += 1
    return count


def _normalize_s5000_opt_report(opt_report: dict[str, Any], top_k: int, *, graph_captures: int = 0) -> dict[str, Any]:
    raw_kernels = opt_report.get("kernels", [])
    top_kernels = [
        {
            "kernel": r["kernel"],
            "calls": int(r["calls"]),
            "total_gpu_ms": round(float(r["total_gpu_ms"]), 3),
            "mean_gpu_us": round(float(r["mean_gpu_us"]), 2),
            "gpu_percent": round(float(r["gpu_percent"]), 2),
        }
        for r in raw_kernels[:top_k]
    ]
    anomalies: list[dict[str, Any]] = []
    next_actions: list[str] = []
    for finding in opt_report.get("findings", []):
        name = str(finding.get("name", "Bottleneck"))
        code, kb_id = _OPT_FINDING_META.get(name, ("S5000_OPT_FINDING", ""))
        evidence = finding.get("evidence", [])
        action = str(finding.get("action", ""))
        entry: dict[str, Any] = {
            "severity": "warn",
            "code": code,
            "message": f"{name}: {', '.join(str(e) for e in evidence[:5])}",
        }
        if kb_id:
            entry["kb_id"] = kb_id
        anomalies.append(entry)
        if action:
            next_actions.append(action)
    if graph_captures >= 1400:
        anomalies.append({
            "severity": "warn",
            "code": "GRAPH_CAP_APPROACHING_1900",
            "kb_id": "S5000-LLM-001",
            "message": f"Observed {graph_captures} graph captures/instantiations (MUSA live executable cap ~1,900).",
        })
        next_actions.append("Use `cngpu opt graph-budget` / FULL_DECODE_ONLY geometric capture sizes (<=1,750 live graphs).")
    return {
        "profiler_provider": "s5000_opt",
        "activities": list(opt_report.get("activities", [])),
        "total_gpu_ms": round(float(opt_report.get("total_gpu_ms", 0.0)), 3),
        "unique_kernels": len(raw_kernels),
        "total_kernel_calls": sum(int(r.get("calls", 0)) for r in raw_kernels),
        "graph_replays": int(opt_report.get("graph_replays", 0)),
        "graph_captures": graph_captures,
        "top_kernels": top_kernels,
        "anomalies": anomalies,
        "next_actions": next_actions,
    }


def _run_with_fd1_capture(fn):
    captured = io.StringIO()
    saved_fd1: int | None = None
    native_out_text = ""
    with tempfile.TemporaryFile(mode="w+b") as fd_buf:
        try:
            sys.stdout.flush()
            try:
                saved_fd1 = os.dup(1)
                os.dup2(fd_buf.fileno(), 1)
            except OSError:
                saved_fd1 = None
            with redirect_stdout(captured):
                result = fn()
        finally:
            if saved_fd1 is not None:
                try:
                    sys.stdout.flush()
                except Exception:
                    pass
                os.dup2(saved_fd1, 1)
                os.close(saved_fd1)
            fd_buf.seek(0)
            native_out_text = fd_buf.read().decode("utf-8", errors="replace")
    return result, (native_out_text + captured.getvalue()).strip()


def run_profile(
    backend: HardwareBackend,
    *,
    trace_file: Path | None = None,
    script_path: Path | None = None,
    script_args: list[str] | None = None,
    top_k: int = 15,
    trace_out: Path | None = None,
) -> AgentResponse:
    timer = Timer()
    artifacts: list[dict[str, str]] = []
    script_stdout = ""
    report: dict[str, Any] | None = None

    try:
        import s5000_opt.profiler as _opt_profiler
    except Exception:
        _opt_profiler = None

    try:
        if trace_file is not None:
            if not trace_file.is_file():
                return AgentResponse(
                    command="profile",
                    backend=backend.name,
                    status="fail",
                    exit_code=EXIT_ERROR,
                    elapsed_ms=timer.elapsed_ms,
                    summary=f"Trace file not found: {trace_file}",
                )
            raw = json.loads(trace_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                events = raw.get("traceEvents")
                if events is None:
                    events = []
            else:
                events = raw
            if not isinstance(events, list):
                return AgentResponse(
                    command="profile",
                    backend=backend.name,
                    status="fail",
                    exit_code=EXIT_ERROR,
                    elapsed_ms=timer.elapsed_ms,
                    summary=f"Invalid Chrome trace JSON in {trace_file}: traceEvents must be a list.",
                )
            activities = ["trace_file"]
            artifacts.append({"kind": "input_trace", "path": str(trace_file.resolve())})
            if _opt_profiler is not None and hasattr(_opt_profiler, "_summarize"):
                report = _normalize_s5000_opt_report(
                    _opt_profiler._summarize(events, activities),
                    top_k=top_k,
                    graph_captures=_count_graph_captures(events),
                )
            else:
                report = summarize_trace_events(events, activities, top_k=top_k)
                report["profiler_provider"] = "builtin"
        elif script_path is not None:
            if not script_path.is_file():
                return AgentResponse(
                    command="profile",
                    backend=backend.name,
                    status="fail",
                    exit_code=EXIT_ERROR,
                    elapsed_ms=timer.elapsed_ms,
                    summary=f"Script file not found: {script_path}",
                )
            if _opt_profiler is not None and trace_out is None:
                opt_rep, script_stdout = _run_with_fd1_capture(
                    lambda: _opt_profiler.profile_script(str(script_path), script_args or [])
                )
                report = _normalize_s5000_opt_report(opt_rep, top_k=top_k)
            else:
                events, activities, script_stdout = _profile_python_script(str(script_path), script_args or [], trace_out)
                if trace_out is not None:
                    artifacts.append({"kind": "chrome_trace", "path": str(trace_out.resolve())})
                if _opt_profiler is not None and hasattr(_opt_profiler, "_summarize"):
                    report = _normalize_s5000_opt_report(
                        _opt_profiler._summarize(events, activities),
                        top_k=top_k,
                        graph_captures=_count_graph_captures(events),
                    )
                else:
                    report = summarize_trace_events(events, activities, top_k=top_k)
                    report["profiler_provider"] = "builtin"
        else:
            return AgentResponse(
                command="profile",
                backend=backend.name,
                status="fail",
                exit_code=EXIT_ERROR,
                elapsed_ms=timer.elapsed_ms,
                summary="Provide either --trace <trace.json> or `-- <script.py> [args...]`.",
            )
    except Exception as exc:
        return AgentResponse(
            command="profile",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=f"Profiling failed: {exc}",
        )

    assert report is not None
    if script_stdout:
        report["script_stdout_tail"] = truncate_text(script_stdout, 1200)
    anomalies = report.pop("anomalies")
    next_actions = report.pop("next_actions")
    status = "warn" if anomalies else "ok"
    summary = (
        f"Profiled ({report.get('profiler_provider', 'builtin')}) {report['total_kernel_calls']} kernel calls "
        f"({report['unique_kernels']} unique, total {report['total_gpu_ms']} ms, "
        f"graph_replays={report['graph_replays']}), {len(anomalies)} bottleneck finding(s)."
    )
    return AgentResponse(
        command="profile",
        backend=backend.name,
        status=status,
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=summary,
        facts=report,
        anomalies=anomalies,
        next_actions=next_actions,
        artifacts=artifacts,
    )


def format_profile_human(resp: AgentResponse) -> str:
    f = resp.facts
    if not f:
        return f"[cngpu profile] status={resp.status}: {resp.summary}"
    lines = [
        f"[cngpu profile] {resp.summary}",
        f"{'Kernel':<56} {'Calls':>7} {'Total ms':>10} {'Mean us':>9} {'% GPU':>7}",
        "-" * 93,
    ]
    for row in f.get("top_kernels", []):
        kname = row["kernel"]
        if len(kname) > 55:
            kname = kname[:52] + "..."
        lines.append(
            f"{kname:<56} {row['calls']:>7} {row['total_gpu_ms']:>10.3f} "
            f"{row['mean_gpu_us']:>9.2f} {row['gpu_percent']:>6.2f}%"
        )
    if resp.anomalies:
        lines.append("Findings:")
        for a in resp.anomalies:
            lines.append(f"  - [{a['severity'].upper()}] {a['code']} ({a.get('kb_id', '')}): {a['message']}")
    return "\n".join(lines)
