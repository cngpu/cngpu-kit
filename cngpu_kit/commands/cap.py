"""`cngpu cap`: per-card reusable capability & wheel discovery (search / show / check)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from ..backends.base import HardwareBackend
from ..manifests import build_dynamic_capabilities
from ..schema import EXIT_CHECK_FAIL, EXIT_ENV_FAIL, EXIT_ERROR, EXIT_OK, AgentResponse, Timer, truncate_text
from .guard import GUARD_FAIL, load_guards, run_guard
from .kb import load_capabilities


def _safe_find_spec(module_name: str | None) -> bool:
    if not module_name:
        return False
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError, AttributeError):
        return False


def _infer_known_repo_roots() -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for repo_slug, pkg_name in (
        ("cngpu/s5000-infra", "s5000_opt"),
        ("cngpu/s5000-sim-lab", "sim_integration"),
        ("cngpu/zw810e-infra", "ppu_opt"),
        ("lx6800/s4000-infra", "s4000_opt"),
    ):
        try:
            spec = importlib.util.find_spec(pkg_name)
            if spec and spec.origin:
                roots[repo_slug] = Path(spec.origin).resolve().parent.parent
        except Exception:
            pass
    if Path("/workspace/s5000-infer-opt").is_dir():
        roots.setdefault("cngpu/s5000-infra", Path("/workspace/s5000-infer-opt"))
    return roots


def _probe_availability(cap: dict[str, Any], known_roots: dict[str, Path]) -> dict[str, Any]:
    py_mod = cap.get("python_module")
    py_ok = _safe_find_spec(py_mod)

    local_path: str | None = None
    repo_rel = cap.get("repo_path")
    root_str = cap.get("local_repo_root")
    root = Path(root_str) if root_str else known_roots.get(str(cap.get("source_repo", "")))
    if root and repo_rel:
        cand = (root / str(repo_rel)).resolve()
        if cand.exists():
            local_path = str(cand)

    return {
        "available": bool(py_ok or local_path),
        "python_importable": py_ok,
        "local_path": local_path,
    }


def _load_all_caps(
    backend: HardwareBackend,
    manifest_dirs: list[Path] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    card_id = getattr(backend, "card_id", "mtt_s5000")
    builtin = load_capabilities(card_id=card_id)
    caps, mf_paths = build_dynamic_capabilities(builtin, card_id=card_id, extra_paths=manifest_dirs)
    known_roots = _infer_known_repo_roots()
    enriched = [{**c, **_probe_availability(c, known_roots)} for c in caps]
    return enriched, mf_paths


def run_cap_search(
    backend: HardwareBackend,
    *,
    query: str = "",
    task: str | None = None,
    installed_only: bool = False,
    manifest_dirs: list[Path] | None = None,
    limit: int = 20,
) -> AgentResponse:
    timer = Timer()
    caps, mf_paths = _load_all_caps(backend, manifest_dirs=manifest_dirs)
    q_low = query.strip().lower()
    q_tokens = [tok for tok in re.split(r"[^a-z0-9_.\-/+]+", q_low) if len(tok) >= 2]
    task_low = task.strip().lower() if task else None

    scored: list[tuple[int, dict[str, Any]]] = []
    for c in caps:
        if installed_only and not c.get("available"):
            continue
        tags = [str(t).lower() for t in c.get("tasks", [])]
        if task_low and not any(task_low in t for t in tags):
            continue

        score = 0
        if not q_low:
            score = 1
        else:
            cid = str(c.get("id", "")).lower()
            name = str(c.get("name", "")).lower()
            summary = str(c.get("summary", "")).lower()
            repo = str(c.get("source_repo", "")).lower()
            if q_low == cid or q_low in tags:
                score += 12
            if q_low in name or q_low in summary or q_low in cid:
                score += 8
            hay = " ".join([cid, name, " ".join(tags), summary, repo])
            for tok in q_tokens:
                if tok in tags:
                    score += 5
                elif tok in hay:
                    score += 2
        if score > 0:
            scored.append((score, c))

    scored.sort(key=lambda pair: (-pair[0], not pair[1].get("available", False), pair[1].get("id", "")))
    matches = [
        {
            "id": c["id"],
            "title": c.get("title") or c.get("name", ""),
            "name": c.get("name") or c.get("title", ""),
            "kind": c.get("kind", ""),
            "type": c.get("type", ""),
            "card": c.get("card", ""),
            "tasks": c.get("tasks", []),
            "source_repo": c.get("source_repo", ""),
            "source": c.get("source", "builtin"),
            "available": c.get("available", False),
            "python_importable": c.get("python_importable", False),
            "local_path": c.get("local_path"),
            "summary": c.get("summary", ""),
            "reference_metrics": c.get("reference_metrics", ""),
            "verified_by": c.get("verified_by", ""),
            "match_score": sc,
        }
        for sc, c in scored[:limit]
    ]
    next_actions = [f"Run `cngpu cap show {m['id']} --json` for install steps, snippet, and verify command." for m in matches[:2]]
    return AgentResponse(
        command="cap search",
        backend=backend.name,
        status="ok",
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=f"Matched {len(matches)} capability(ies) for {getattr(backend, 'card_id', 'mtt_s5000')} ({sum(1 for m in matches if m['available'])} available locally).",
        facts={
            "card": getattr(backend, "card_id", "mtt_s5000").replace("_", "-"),
            "query": query,
            "task": task,
            "manifests_loaded": mf_paths,
            "count": len(matches),
            "capabilities": matches,
        },
        next_actions=next_actions,
    )


def run_cap_show(
    backend: HardwareBackend,
    cap_id: str,
    *,
    manifest_dirs: list[Path] | None = None,
) -> AgentResponse:
    timer = Timer()
    caps, _ = _load_all_caps(backend, manifest_dirs=manifest_dirs)
    target = cap_id.strip().lower()
    for c in caps:
        if str(c.get("id", "")).lower() == target:
            next_actions: list[str] = []
            if not c.get("available") and c.get("install"):
                next_actions.append(f"Install first: {c['install']}")
            elif c.get("verify_cmd"):
                next_actions.append(f"Verify with: {c['verify_cmd']}")
            return AgentResponse(
                command="cap show",
                backend=backend.name,
                status="ok",
                exit_code=EXIT_OK,
                elapsed_ms=timer.elapsed_ms,
                summary=f"{c['id']}: {c.get('name', '')} (available={c.get('available')}).",
                facts={"capability": c},
                next_actions=next_actions,
            )
    return AgentResponse(
        command="cap show",
        backend=backend.name,
        status="fail",
        exit_code=EXIT_ERROR,
        elapsed_ms=timer.elapsed_ms,
        summary=f"Unknown capability id: {cap_id}. Run `cngpu cap search` to list available capabilities.",
    )


def run_cap_check(
    backend: HardwareBackend,
    cap_id: str,
    *,
    manifest_dirs: list[Path] | None = None,
    with_guard: bool = False,
) -> AgentResponse:
    """Check whether a capability is importable or locally present in this environment."""
    timer = Timer()
    caps, _ = _load_all_caps(backend, manifest_dirs=manifest_dirs)
    target = cap_id.strip().lower()
    cap = next((c for c in caps if str(c.get("id", "")).lower() == target), None)
    if cap is None:
        return AgentResponse(
            command="cap check",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=f"Unknown capability id: {cap_id}.",
        )

    py_mod = cap.get("python_module")
    local_path = cap.get("local_path")
    import_check: dict[str, Any] = {"attempted": False}
    ready = False
    anomalies: list[dict[str, Any]] = []

    if py_mod:
        import_check["attempted"] = True
        import_check["module"] = py_mod
        # If local repo root is present, add its parent to PYTHONPATH for the check probe
        env_extra = None
        if local_path:
            repo_root = cap.get("local_repo_root")
            if not repo_root:
                roots = _infer_known_repo_roots()
                r = roots.get(str(cap.get("source_repo", "")))
                repo_root = str(r) if r else None
            if repo_root:
                import os

                env_extra = os.environ.copy()
                prev = env_extra.get("PYTHONPATH", "")
                env_extra["PYTHONPATH"] = f"{repo_root}:{prev}" if prev else repo_root
        try:
            proc = subprocess.run(
                [sys.executable, "-c", f"import {py_mod}; print('IMPORT_OK')"],
                env=env_extra,
                capture_output=True,
                text=True,
                timeout=12.0,
                check=False,
            )
            import_check["returncode"] = proc.returncode
            if proc.returncode == 0 and "IMPORT_OK" in proc.stdout:
                import_check["status"] = "ok"
                ready = True
            else:
                err_tail = truncate_text((proc.stderr or proc.stdout).strip(), 500)
                import_check["status"] = "error"
                import_check["error"] = err_tail
                anomalies.append({
                    "severity": "error",
                    "code": "CAP_IMPORT_FAILED",
                    "message": f"Failed to import `{py_mod}`: {err_tail.splitlines()[-1] if err_tail else proc.returncode}",
                })
        except (OSError, subprocess.TimeoutExpired) as exc:
            import_check["status"] = "error"
            import_check["error"] = str(exc)
            anomalies.append({"severity": "error", "code": "CAP_IMPORT_TIMEOUT", "message": str(exc)})
    elif local_path:
        ready = True
    else:
        anomalies.append({
            "severity": "error",
            "code": "CAP_NOT_FOUND",
            "message": f"Capability `{cap['id']}` is not installed or cloned locally.",
        })

    card_id = getattr(backend, "card_id", "mtt_s5000")
    linked_guards = [
        g["id"]
        for g in load_guards(card_id=card_id)
        if str(g.get("capability_id", "")).lower() == str(cap["id"]).lower()
    ]
    guard_report: dict[str, Any] | None = None
    guard_failed = False
    if ready and with_guard and linked_guards:
        g_resp = run_guard(backend, cap_id=cap["id"])
        guard_report = {
            "status": g_resp.status,
            "counts": g_resp.facts.get("counts"),
            "results": g_resp.facts.get("results"),
        }
        if g_resp.facts.get("counts", {}).get(GUARD_FAIL, 0) > 0:
            guard_failed = True
            anomalies.extend(g_resp.anomalies)

    next_actions: list[str] = []
    if not ready and cap.get("install"):
        next_actions.append(f"Install: {cap['install']}")
    elif ready and linked_guards and not with_guard:
        next_actions.append(f"Run performance baseline guard: cngpu cap check {cap['id']} --with-guard --json")
    elif ready and cap.get("verify_cmd"):
        next_actions.append(f"Full verify: {cap['verify_cmd']}")

    final_status = "fail" if (not ready or guard_failed) else "ok"
    final_exit = EXIT_ENV_FAIL if not ready else (EXIT_CHECK_FAIL if guard_failed else EXIT_OK)

    return AgentResponse(
        command="cap check",
        backend=backend.name,
        status=final_status,
        exit_code=final_exit,
        elapsed_ms=timer.elapsed_ms,
        summary=(
            f"Capability `{cap['id']}` is {'ready' if ready else 'not ready'}"
            f"{' (guard FAILED)' if guard_failed else (' (guard checked)' if guard_report else '')} "
            f"(python_module={py_mod or 'n/a'}, local_path={local_path or 'none'})."
        ),
        facts={
            "id": cap["id"],
            "ready": ready,
            "python_module": py_mod,
            "local_path": local_path,
            "import_check": import_check,
            "linked_guards": linked_guards,
            "guard": guard_report,
            "install": cap.get("install"),
            "verify_cmd": cap.get("verify_cmd"),
        },
        anomalies=anomalies,
        next_actions=next_actions,
    )


def format_cap_human(resp: AgentResponse) -> str:
    f = resp.facts
    lines = [f"[cngpu {resp.command}] {resp.summary}"]
    if "capability" in f:
        c = f["capability"]
        lines.extend([
            f"ID        : {c['id']} ({c.get('card')}, {'AVAILABLE' if c.get('available') else 'NOT INSTALLED'})",
            f"Name      : {c.get('name')}",
            f"Repo      : {c.get('source_repo')} ({c.get('repo_path')})",
            f"Tasks     : {', '.join(c.get('tasks', []))}",
            f"Summary   : {c.get('summary')}",
            f"Metrics   : {c.get('reference_metrics')} [{c.get('verified_by', '')}]",
            f"Install   : {c.get('install')}",
            f"Verify    : {c.get('verify_cmd')}",
            "Snippet   :",
        ])
        for ln in str(c.get("snippet", "")).splitlines():
            lines.append(f"  {ln}")
    elif "capabilities" in f:
        for c in f["capabilities"]:
            avail = "AVAILABLE" if c.get("available") else "install-needed"
            lines.append(f"  - {c['id']:<22} [{avail:<14}] {c['name']} ({c['source_repo']})")
            lines.append(f"      Tasks: {', '.join(c.get('tasks', [])[:6])} | {c.get('reference_metrics', '')}")
    elif resp.command == "cap check" and f:
        lines.append(f"  Ready     : {f.get('ready')} (module={f.get('python_module')}, path={f.get('local_path')})")
        if resp.anomalies:
            for a in resp.anomalies:
                lines.append(f"  [{a['severity'].upper()}] {a['code']}: {a['message']}")
    return "\n".join(lines)
