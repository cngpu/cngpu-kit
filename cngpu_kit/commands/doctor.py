"""`cngpu doctor`: structured hardware, driver, ABI, RDMA, EGL, and invariant diagnostics."""
from __future__ import annotations

from ..backends.base import HardwareBackend
from ..schema import EXIT_ENV_FAIL, EXIT_OK, AgentResponse, Timer


def run_doctor(
    backend: HardwareBackend,
    quick: bool = False,
    require_gpu: bool = False,
) -> AgentResponse:
    timer = Timer()
    try:
        facts, anomalies, next_actions = backend.collect_doctor_facts(quick=quick, require_gpu=require_gpu)
    except TypeError:
        facts, anomalies, next_actions = backend.collect_doctor_facts(quick=quick)

    gpu_count = facts.get("gpus", {}).get("count", 0)
    idle_count = len(facts.get("gpus", {}).get("idle_indices", []))

    # Enforce strict consistency between severity, status, and exit_code:
    # - Any severity=="error" => status="fail", exit_code=EXIT_ENV_FAIL (2)
    # - Else any severity=="warn" => status="warn", exit_code=0
    # - Else => status="ok", exit_code=0
    if require_gpu and gpu_count == 0:
        for a in anomalies:
            if a.get("code") == "NO_MUSA_GPU_DETECTED":
                a["severity"] = "error"
        if not any(a.get("severity") == "error" for a in anomalies):
            anomalies.append({
                "severity": "error",
                "code": "NO_GPU_DETECTED",
                "message": "--require-gpu was set, but 0 GPUs were detected.",
            })
    elif not require_gpu and gpu_count == 0:
        for a in anomalies:
            if a.get("code") == "NO_MUSA_GPU_DETECTED" and a.get("severity") == "error":
                a["severity"] = "warn"

    has_error = any(a.get("severity") == "error" for a in anomalies)
    has_warn = any(a.get("severity") == "warn" for a in anomalies)

    if has_error:
        status = "fail"
        exit_code = EXIT_ENV_FAIL
    elif has_warn:
        status = "warn"
        exit_code = EXIT_OK
    else:
        status = "ok"
        exit_code = EXIT_OK

    provider = facts.get("doctor_provider", "builtin")
    summary = (
        f"{backend.vendor} {backend.arch} ({provider}): {gpu_count} GPU(s) detected ({idle_count} idle), "
        f"{len(facts.get('python_packages', {}))} tracked Python packages, "
        f"{len(anomalies)} finding(s)."
    )
    return AgentResponse(
        command="doctor",
        backend=backend.name,
        status=status,
        exit_code=exit_code,
        elapsed_ms=timer.elapsed_ms,
        summary=summary,
        facts=facts,
        anomalies=anomalies,
        next_actions=next_actions,
    )


def format_doctor_human(resp: AgentResponse) -> str:
    f = resp.facts
    gpus = f.get("gpus", {})
    musa = f.get("musa", {})
    lines = [
        f"[cngpu doctor] status={resp.status} backend={resp.backend} ({resp.elapsed_ms:.0f} ms)",
        f"Host: Python {f.get('host', {}).get('python')} | {f.get('host', {}).get('platform')}",
        f"GPUs: {gpus.get('count', 0)} total | idle={gpus.get('idle_indices', [])} | busy={gpus.get('busy_indices', [])}",
        f"MUSA: mcc={musa.get('mcc_version') or musa.get('mcc') or 'missing'} | "
        f"peermem={musa.get('peermem', {}).get('status')} | headless_no_egl={musa.get('egl_icd', {}).get('headless_server')}",
    ]
    attrs = musa.get("driver_attributes", {})
    if attrs:
        lines.append("Driver attrs: " + ", ".join(f"{k}={v}" for k, v in attrs.items()))
    pkgs = f.get("python_packages", {})
    if pkgs:
        lines.append("Packages: " + ", ".join(f"{k}=={v}" for k, v in sorted(pkgs.items())))
    if resp.anomalies:
        lines.append("Findings:")
        for a in resp.anomalies:
            kb = f" [{a['kb_id']}]" if a.get("kb_id") else ""
            lines.append(f"  - [{a['severity'].upper()}] {a['code']}{kb}: {a['message']}")
    if resp.next_actions:
        lines.append("Next actions:")
        for act in resp.next_actions:
            lines.append(f"  * {act}")
    return "\n".join(lines)
