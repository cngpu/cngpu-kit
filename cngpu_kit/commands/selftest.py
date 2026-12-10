"""`cngpu selftest`: executable errata version matrix with 4-state verdicts and cross-SDK diffing."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from ..backends.base import HardwareBackend
from ..probes.base import (
    VERDICT_ABSENT,
    VERDICT_INCONCLUSIVE,
    VERDICT_PRESENT,
    VERDICT_SKIPPED,
    ProbeResult,
    collect_environment,
    get_probe,
)
from ..schema import EXIT_CHECK_FAIL, EXIT_ERROR, EXIT_OK, AgentResponse, Timer
from .kb import load_errata

VALID_SUITES = ("static", "mcc", "runtime")


def run_single_entry_probe(entry: dict[str, Any]) -> ProbeResult:
    """Execute one errata entry's registered probe, strictly preserving 4-state verdicts."""
    kb_id = str(entry.get("id", "UNKNOWN"))
    probe_spec = entry.get("probe") or {}
    kind = str(probe_spec.get("kind", "none"))
    suite = str(probe_spec.get("suite", "none"))
    impl = probe_spec.get("impl")
    timeout_s = float(probe_spec.get("timeout_s") or 20.0)
    timeout_s = min(max(timeout_s, 1.0), 30.0)

    if kind == "none" or not impl:
        return ProbeResult(
            kb_id=kb_id,
            suite=suite,
            kind=kind,
            verdict=VERDICT_SKIPPED,
            elapsed_ms=0.0,
            detail=str(probe_spec.get("positive_signal") or "No automated probe defined for this entry."),
        )

    fn = get_probe(str(impl))
    if fn is None:
        return ProbeResult(
            kb_id=kb_id,
            suite=suite,
            kind=kind,
            verdict=VERDICT_SKIPPED,
            elapsed_ms=0.0,
            detail=f"Probe implementation `{impl}` is not registered in this build.",
        )

    t0 = time.monotonic()
    try:
        res = fn(entry, timeout_s)
        if not isinstance(res, ProbeResult):
            return ProbeResult(
                kb_id=kb_id,
                suite=suite,
                kind=kind,
                verdict=VERDICT_INCONCLUSIVE,
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
                detail=f"Probe `{impl}` returned unexpected object: {type(res).__name__}",
            )
        # Structural calibration gate: `absent` is a positive claim that only a
        # positively calibrated probe may make; uncalibrated negatives downgrade to inconclusive.
        if res.verdict == VERDICT_ABSENT and not probe_spec.get("calibrated_positive"):
            ev = dict(res.evidence)
            ev["uncalibrated_raw_verdict"] = VERDICT_ABSENT
            return ProbeResult(
                kb_id=res.kb_id,
                suite=res.suite,
                kind=res.kind,
                verdict=VERDICT_INCONCLUSIVE,
                elapsed_ms=res.elapsed_ms,
                detail=(
                    f"{res.detail} [downgraded from absent: probe has no recorded positive "
                    "calibration; negative result cannot distinguish fixed-vs-weak-probe]"
                ),
                evidence=ev,
            )
        return res
    except Exception as exc:
        return ProbeResult(
            kb_id=kb_id,
            suite=suite,
            kind=kind,
            verdict=VERDICT_INCONCLUSIVE,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            detail=f"Probe `{impl}` raised {type(exc).__name__}: {exc}",
        )


def diff_selftest_matrices(baseline: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Compare two selftest snapshots across SDK/driver versions."""
    base_map = {r["kb_id"]: r["verdict"] for r in baseline.get("results", []) if "kb_id" in r}
    curr_map = {r["kb_id"]: r["verdict"] for r in current.get("results", []) if "kb_id" in r}

    fixed: list[str] = []
    regressed: list[str] = []
    still_present: list[str] = []
    still_absent: list[str] = []
    changed: list[dict[str, str]] = []

    for kb_id in sorted(set(base_map) | set(curr_map)):
        bv = base_map.get(kb_id, "missing")
        cv = curr_map.get(kb_id, "missing")
        if bv == VERDICT_PRESENT and cv == VERDICT_ABSENT:
            fixed.append(kb_id)
        elif bv == VERDICT_ABSENT and cv == VERDICT_PRESENT:
            regressed.append(kb_id)
        elif bv == VERDICT_PRESENT and cv == VERDICT_PRESENT:
            still_present.append(kb_id)
        elif bv == VERDICT_ABSENT and cv == VERDICT_ABSENT:
            still_absent.append(kb_id)
        if bv != cv:
            changed.append({"kb_id": kb_id, "baseline": bv, "current": cv})

    base_env = baseline.get("environment", {})
    curr_env = current.get("environment", {})
    env_diff: dict[str, dict[str, Any]] = {}
    for key in (
        "driver_version",
        "mthreads_gmi_version",
        "musa_sdk_version",
        "mcc_version",
        "ppu_sdk_version",
        "hggc_version",
        "ppu_clang_version",
        "nvcc_version",
        "kernel",
        "gpu_model",
    ):
        if base_env.get(key) != curr_env.get(key):
            env_diff[key] = {"baseline": base_env.get(key), "current": curr_env.get(key)}

    return {
        "fixed": fixed,
        "regressed": regressed,
        "still_present": still_present,
        "still_absent": still_absent,
        "changed": changed,
        "environment_diff": env_diff,
    }


def run_experimental_entry_probe(entry: dict[str, Any]) -> ProbeResult | None:
    """Run an entry's optional experimental_impl probe (excluded from main matrix counts)."""
    kb_id = str(entry.get("id", "UNKNOWN"))
    probe_spec = entry.get("probe") or {}
    impl = probe_spec.get("experimental_impl")
    if not impl:
        return None
    timeout_s = min(max(float(probe_spec.get("experimental_timeout_s") or 25.0), 1.0), 30.0)
    fn = get_probe(str(impl))
    if fn is None:
        return ProbeResult(
            kb_id=kb_id,
            suite="experimental",
            kind="experimental",
            verdict=VERDICT_SKIPPED,
            elapsed_ms=0.0,
            detail=f"Experimental probe `{impl}` is not registered in this build.",
        )
    t0 = time.monotonic()
    try:
        res = fn(entry, timeout_s)
        if not isinstance(res, ProbeResult):
            return ProbeResult(
                kb_id=kb_id,
                suite="experimental",
                kind="experimental",
                verdict=VERDICT_INCONCLUSIVE,
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
                detail=f"Experimental probe `{impl}` returned unexpected object: {type(res).__name__}",
            )
        return res
    except Exception as exc:
        return ProbeResult(
            kb_id=kb_id,
            suite="experimental",
            kind="experimental",
            verdict=VERDICT_INCONCLUSIVE,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            detail=f"Experimental probe `{impl}` raised {type(exc).__name__}: {exc}",
        )


def run_selftest(
    backend: HardwareBackend,
    *,
    suites: list[str] | None = None,
    kb_ids: list[str] | None = None,
    out_path: Path | None = None,
    diff_path: Path | None = None,
    fail_on_regression: bool = False,
    experimental: bool = False,
) -> AgentResponse:
    timer = Timer()
    card_id = getattr(backend, "card_id", "mtt_s5000")
    entries = load_errata(card_id=card_id)
    wanted_suites = {s.strip().lower() for s in (suites or []) if s.strip()}
    if "all" in wanted_suites:
        wanted_suites.clear()
    wanted_ids = {k.strip().upper() for k in (kb_ids or []) if k.strip()}

    selected: list[dict[str, Any]] = []
    for entry in entries:
        eid = str(entry.get("id", "")).upper()
        esuite = str((entry.get("probe") or {}).get("suite", "none")).lower()
        if wanted_ids and eid not in wanted_ids:
            continue
        if wanted_suites and esuite not in wanted_suites:
            continue
        selected.append(entry)

    if wanted_ids and not selected:
        return AgentResponse(
            command="selftest",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=f"No errata entries matched --id {sorted(wanted_ids)}.",
        )

    environment = collect_environment(card_id=card_id)
    results: list[dict[str, Any]] = []
    counts = {
        VERDICT_PRESENT: 0,
        VERDICT_ABSENT: 0,
        VERDICT_SKIPPED: 0,
        VERDICT_INCONCLUSIVE: 0,
    }

    for entry in selected:
        res = run_single_entry_probe(entry)
        counts[res.verdict] += 1
        row = res.to_dict()
        row["title"] = entry.get("title", "")
        row["source_repo"] = entry.get("source_repo", "")
        row["verified_by"] = entry.get("verified_by", "")
        results.append(row)

    experimental_results: list[dict[str, Any]] = []
    experimental_counts = {
        VERDICT_PRESENT: 0,
        VERDICT_ABSENT: 0,
        VERDICT_SKIPPED: 0,
        VERDICT_INCONCLUSIVE: 0,
    }
    if experimental:
        exp_pool = selected if wanted_ids else entries
        for entry in exp_pool:
            exp_res = run_experimental_entry_probe(entry)
            if exp_res is None:
                continue
            experimental_counts[exp_res.verdict] += 1
            erow = exp_res.to_dict()
            erow["experimental_impl"] = (entry.get("probe") or {}).get("experimental_impl")
            erow["title"] = entry.get("title", "")
            experimental_results.append(erow)

    snapshot: dict[str, Any] = {
        "schema_version": "cngpu-selftest/v1",
        "backend": backend.name,
        "environment": environment,
        "counts": counts,
        "results": results,
    }
    if experimental:
        snapshot["experimental_counts"] = experimental_counts
        snapshot["experimental"] = experimental_results

    artifacts: list[dict[str, str]] = []
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        artifacts.append({"kind": "selftest_baseline", "path": str(out_path.resolve())})

    diff_report: dict[str, Any] | None = None
    if diff_path is not None:
        if not diff_path.is_file():
            return AgentResponse(
                command="selftest",
                backend=backend.name,
                status="fail",
                exit_code=EXIT_ERROR,
                elapsed_ms=timer.elapsed_ms,
                summary=f"Baseline file not found for --diff: {diff_path}",
            )
        baseline_raw = json.loads(diff_path.read_text(encoding="utf-8"))
        # Accept either raw snapshot JSON or full `cngpu selftest --json` AgentResponse envelope
        if "facts" in baseline_raw and isinstance(baseline_raw["facts"], dict) and "results" in baseline_raw["facts"]:
            baseline_data = baseline_raw["facts"]
        else:
            baseline_data = baseline_raw
        diff_report = diff_selftest_matrices(baseline_data, snapshot)

    anomalies: list[dict[str, Any]] = []
    next_actions: list[str] = []
    for r in results:
        if r["verdict"] == VERDICT_PRESENT:
            anomalies.append({
                "severity": "warn",
                "code": "ERRATA_PRESENT",
                "kb_id": r["kb_id"],
                "message": f"{r['kb_id']} ({r['suite']}): {r['detail']}",
            })
            if len(next_actions) < 5:
                next_actions.append(f"Run `cngpu fix show {r['kb_id']}` or `cngpu fix verify {r['kb_id']}`.")

    regressed = diff_report["regressed"] if diff_report else []
    if regressed:
        anomalies.append({
            "severity": "error",
            "code": "SDK_REGRESSION",
            "message": f"Regressed errata (absent -> present) vs {diff_path}: {regressed}",
        })

    if fail_on_regression and regressed:
        status = "fail"
        exit_code = EXIT_CHECK_FAIL
    elif counts[VERDICT_PRESENT] > 0 or counts[VERDICT_INCONCLUSIVE] > 0:
        status = "warn"
        exit_code = EXIT_OK
    else:
        status = "ok"
        exit_code = EXIT_OK

    summary = (
        f"Selftest ({len(results)} errata): "
        f"present={counts[VERDICT_PRESENT]}, absent={counts[VERDICT_ABSENT]}, "
        f"skipped={counts[VERDICT_SKIPPED]}, inconclusive={counts[VERDICT_INCONCLUSIVE]}."
    )
    if diff_report is not None:
        summary += f" Diff vs baseline: fixed={len(diff_report['fixed'])}, regressed={len(diff_report['regressed'])}."

    facts: dict[str, Any] = {
        "schema_version": "cngpu-selftest/v1",
        "environment": environment,
        "counts": counts,
        "results": results,
    }
    if experimental:
        facts["experimental_counts"] = experimental_counts
        facts["experimental"] = experimental_results
    if diff_report is not None:
        facts["diff"] = diff_report

    return AgentResponse(
        command="selftest",
        backend=backend.name,
        status=status,
        exit_code=exit_code,
        elapsed_ms=timer.elapsed_ms,
        summary=summary,
        facts=facts,
        anomalies=anomalies,
        next_actions=next_actions,
        artifacts=artifacts,
    )


def format_selftest_human(resp: AgentResponse) -> str:
    f = resp.facts
    if not f:
        return f"[cngpu selftest] status={resp.status}: {resp.summary}"
    env = f.get("environment", {})
    lines = [
        f"[cngpu selftest] {resp.summary} ({resp.elapsed_ms:.0f} ms)",
        f"Environment: gpu={env.get('gpu_model') or 'none'} ({env.get('gpu_count', 0)}x) | "
        f"driver={env.get('driver_version') or '?'} | mcc={env.get('mcc_version') or 'none'} | kernel={env.get('kernel')}",
        f"{'ID':<16} {'Suite':<9} {'Kind':<7} {'Verdict':<13} {'ms':>7}  Detail",
        "-" * 96,
    ]
    for r in f.get("results", []):
        detail = str(r.get("detail", ""))
        if len(detail) > 64:
            detail = detail[:61] + "..."
        lines.append(
            f"{r['kb_id']:<16} {r['suite']:<9} {r['kind']:<7} {r['verdict']:<13} {r['elapsed_ms']:>7.1f}  {detail}"
        )
    exp_rows = f.get("experimental")
    if exp_rows:
        lines.append("Experimental probes (excluded from main counts):")
        for r in exp_rows:
            detail = str(r.get("detail", ""))
            if len(detail) > 64:
                detail = detail[:61] + "..."
            lines.append(
                f"  {r['kb_id']:<14} {r['experimental_impl']:<28} {r['verdict']:<13} {r['elapsed_ms']:>7.1f}  {detail}"
            )
    diff = f.get("diff")
    if diff:
        lines.append(
            f"Diff vs baseline: fixed={diff['fixed']} | regressed={diff['regressed']} | "
            f"still_present={len(diff['still_present'])} | env_diff={list(diff['environment_diff'].keys())}"
        )
    return "\n".join(lines)
