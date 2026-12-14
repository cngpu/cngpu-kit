"""Cross-card roofline analysis and CLI. PyTorch runs only in the worker."""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys

from ..backends.base import HardwareBackend
from ..probes.base import collect_environment
from ..schema import AgentResponse, EXIT_ENV_FAIL, EXIT_ERROR, EXIT_TIMEOUT, Timer


def analyze_roofline(raw_report: dict) -> dict:
    """Derive measured ceilings from successful samples. Missing metrics stay null."""
    sweep = sorted(
        (r for r in raw_report.get("memory_sweep", [])
         if r.get("status", "ok") == "ok" and (r.get("bw_gbs") or 0) > 0),
        key=lambda r: r["tensor_mb"],
    )
    hbm = peak_l2 = cliff = None
    if sweep:
        large = [r["bw_gbs"] for r in sweep if r["tensor_mb"] >= 256]
        hbm = median(large) if large else sweep[-1]["bw_gbs"]
        peak_l2 = max(r["bw_gbs"] for r in sweep)
        if peak_l2 > 1.3 * hbm:
            peak_idx = next(i for i, r in enumerate(sweep) if r["bw_gbs"] == peak_l2)
            cliff = next((r.get("rw_mb", 2 * r["tensor_mb"]) for r in sweep[peak_idx + 1:]
                          if r["bw_gbs"] < 0.7 * peak_l2), None)

    peaks = {}
    for dtype in ("fp32", "fp16", "bf16", "int8", "fp8"):
        entry = raw_report.get("compute", {}).get(dtype, {})
        key = "int8_tops" if dtype == "int8" else dtype
        metric = "peak_tops" if dtype == "int8" else "peak_tflops"
        peaks[key] = entry.get(metric) if entry.get("status") == "ok" else None
    ridge = {dt: peaks[dt] * 1000 / hbm if hbm and peaks[dt] is not None else None
             for dt in ("bf16", "fp16", "fp8")}
    ref = peaks["bf16"] or peaks["fp16"]
    fallback = peaks["int8_tops"] is not None and ref is not None and peaks["int8_tops"] < 0.5 * ref
    launch = raw_report.get("launch_overhead", {})
    eager = launch.get("eager_us_per_op")
    graph = launch.get("graph_us_per_op") if launch.get("graph_status") == "ok" else None
    ratio = launch.get("launch_cliff_ratio") or (eager / graph if eager and graph else None)
    pcie = raw_report.get("pcie", {})
    return {
        "hbm_bw_gbs": hbm,
        "peak_l2_bw_gbs": peak_l2,
        "inferred_l2_cliff_mb": cliff,
        "peak_tflops": peaks,
        "ridge_point_flops_per_byte": ridge,
        "int8_scalar_fallback_suspected": fallback,
        "launch_cliff_warning": (eager or 0) >= 12 or (ratio or 0) >= 4,
        "hardware_invariants_draft": {
            "vram_gib_per_gpu": raw_report.get("device", {}).get("vram_gib"),
            "hbm_bandwidth_gb_s": hbm,
            "l2_bandwidth_gb_s": peak_l2,
            "bf16_gemm_peak_tflops": peaks["bf16"],
            "fp16_gemm_peak_tflops": peaks["fp16"],
            "int8_gemm_peak_tops": peaks["int8_tops"],
            "fp8_gemm_peak_tflops": peaks["fp8"],
            "pcie_pinned_h2d_gb_s": pcie.get("pinned_h2d_gbs"),
            "pcie_pinned_d2h_gb_s": pcie.get("pinned_d2h_gbs"),
            "eager_launch_us": eager,
            "graph_launch_us": graph,
        },
    }


def _add_findings(resp: AgentResponse) -> None:
    facts = resp.facts
    analysis = facts["analysis"]

    def add(code, message, action, severity="warn"):
        resp.anomalies.append({"code": code, "severity": severity, "message": message})
        resp.next_actions.append(action)
        if severity == "warn":
            resp.status = "warn"

    if analysis["hbm_bw_gbs"] is None:
        add("NO_MEMORY_BANDWIDTH", "No memory size produced a valid timing.",
            "Check available VRAM and the errors in memory_sweep before using the ridge points.")
    if analysis["int8_scalar_fallback_suspected"]:
        add("INT8_SCALAR_FALLBACK", "INT8 throughput is below half the BF16 or FP16 reference.",
            "Profile _int_mm and compare a vendor INT8 kernel before choosing quantization.")
    if analysis["launch_cliff_warning"]:
        action = ("Capture repeated small kernels in a graph and benchmark replay."
                  if facts["launch_overhead"].get("graph_status") == "ok"
                  else "Batch or fuse small kernels to reduce eager launches.")
        add("EAGER_LAUNCH_CLIFF", "Eager launch costs at least 12 us/op or 4x graph replay.", action)
    invalid = [dt for dt, entry in facts.get("compute", {}).items()
               if any(row["status"] == "invalid" for row in entry.get("results", []))]
    if invalid:
        add("NONFINITE_GEMM", f"Non-finite GEMM samples for {', '.join(invalid)}.",
            "Check the affected shapes and backend operators before using these dtypes.")
    pcie = facts.get("pcie", {})
    faster = []
    for direction in ("h2d", "d2h"):
        pinned = pcie.get(f"pinned_{direction}_gbs")
        pageable = pcie.get(f"pageable_{direction}_gbs")
        if pinned and pageable and pinned >= 1.2 * pageable:
            faster.append(direction.upper())
    if faster:
        add("PINNED_PCIE_ADVANTAGE", f"Pinned memory improves {', '.join(faster)} by at least 20%.",
            "Reuse pinned buffers and benchmark non-blocking transfers in the workload.", "info")


def _run_worker(device: str, gpu: int, quick: bool, timeout_s: float) -> tuple[int, dict]:
    cmd = [sys.executable, "-m", "cngpu_kit.commands._roofline_worker",
           "--device", device, "--gpu", str(gpu)]
    if quick:
        cmd.append("--quick")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return EXIT_TIMEOUT, {"error": f"Roofline worker timed out after {timeout_s:g}s"}
    except OSError as exc:
        return EXIT_ERROR, {"error": str(exc)}

    # Vendor extensions may print banners or diagnostics on either side of the result.
    for line in reversed(proc.stdout.splitlines()):
        try:
            report = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(report, dict) and ("device" in report or "error" in report):
            if proc.returncode or report.get("status") == "fail" or "error" in report:
                code = EXIT_ENV_FAIL if proc.returncode in (0, EXIT_ENV_FAIL) else EXIT_ERROR
                return code, {"error": report.get("error") or f"Worker exited {proc.returncode}"}
            return 0, report
    detail = (proc.stderr or proc.stdout).strip()[-400:]
    code = EXIT_ENV_FAIL if proc.returncode == EXIT_ENV_FAIL else EXIT_ERROR
    return code, {"error": f"Invalid roofline worker output (exit {proc.returncode}) {detail}"}


def run_roofline(backend: HardwareBackend, *, quick: bool = False, device: str = "auto",
                 gpu: int = 0, timeout_s: float = 180, out_path: Path | None = None) -> AgentResponse:
    timer = Timer()
    if not math.isfinite(timeout_s) or timeout_s <= 0 or gpu < 0:
        return AgentResponse(command="roofline", backend=device, status="fail", exit_code=EXIT_ERROR,
                             summary="--timeout must be positive and finite, and --gpu must be non-negative.")
    code, report = _run_worker(device, gpu, quick, timeout_s)
    facts = {"quick": quick, "environment": collect_environment(card_id=backend.card_id)}
    resp = AgentResponse(command="roofline", backend=device, status="fail" if code else "ok",
                         exit_code=code, facts=facts)
    if code:
        resp.summary = report["error"]
        if code == EXIT_ENV_FAIL:
            resp.next_actions.append("Check PyTorch, the vendor extension, and the visible device index.")
        elif code == EXIT_TIMEOUT:
            resp.next_actions.append("Retry with --quick or increase --timeout.")
    else:
        props = report["device"]
        resp.backend = props["backend_type"]
        resp.summary = f"{props.get('name') or 'Accelerator'} ({resp.backend}:{props['device_index']})"
        report.pop("status", None)
        facts.update(report, analysis=analyze_roofline(report))
        _add_findings(resp)

    resp.elapsed_ms = timer.elapsed_ms
    if out_path is not None:
        resp.artifacts.append({"kind": "roofline", "path": str(out_path)})
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(resp.to_json() + "\n", encoding="utf-8")
        except OSError as exc:
            resp.artifacts.clear()
            resp.status, resp.exit_code = "fail", resp.exit_code or EXIT_ERROR
            resp.summary += f" — could not save snapshot: {exc}"
    return resp


def format_roofline_human(resp: AgentResponse) -> str:
    def fmt(value):
        return f"{value:,.2f}".rstrip("0").rstrip(".") if value is not None else "n/a"

    lines = [f"[cngpu roofline] {resp.summary}"]
    analysis = resp.facts.get("analysis")
    if analysis:
        peaks = analysis["peak_tflops"]
        draft = analysis["hardware_invariants_draft"]
        pcie = resp.facts.get("pcie", {})
        lines.extend([
            f"  VRAM {fmt(draft['vram_gib_per_gpu'])} GiB   HBM {fmt(analysis['hbm_bw_gbs'])} GB/s"
            f"   L2 peak {fmt(analysis['peak_l2_bw_gbs'])} GB/s   cliff {fmt(analysis['inferred_l2_cliff_mb'])} MiB",
            "  GEMM (TFLOPS)   " + "   ".join(f"{dt.upper()} {fmt(peaks[dt])}" for dt in ("fp32", "fp16", "bf16", "fp8"))
            + f"   INT8 {fmt(peaks['int8_tops'])} TOPS",
            "  Ridge (FLOP/byte) " + "   ".join(f"{dt.upper()} {fmt(value)}"
                                                for dt, value in analysis["ridge_point_flops_per_byte"].items()),
            f"  Launch (us/op)   eager {fmt(draft['eager_launch_us'])}   graph {fmt(draft['graph_launch_us'])}",
            "  PCIe H2D/D2H (GB/s)   " + "   ".join(
                f"{mode} {fmt(pcie.get(mode + '_h2d_gbs'))}/{fmt(pcie.get(mode + '_d2h_gbs'))}"
                for mode in ("pinned", "pageable")),
        ])
    lines.extend(f"  [{a['code']}] {a['message']}" for a in resp.anomalies)
    lines.extend(f"  - {action}" for action in resp.next_actions)
    lines.extend(f"  Saved {a['path']}" for a in resp.artifacts)
    return "\n".join(lines)
