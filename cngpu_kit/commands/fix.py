"""`cngpu fix`: executable errata remediation (show / apply / verify) with patch & env integration."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
from typing import Any

from ..backends.base import HardwareBackend
from ..manifests import discover_manifests
from ..probes.base import VERDICT_ABSENT, VERDICT_PRESENT
from ..schema import EXIT_CHECK_FAIL, EXIT_ERROR, EXIT_OK, AgentResponse, Timer, truncate_text
from .kb import load_errata
from .selftest import run_single_entry_probe


def _lookup_entry(kb_id: str, card_id: str = "mtt_s5000") -> dict[str, Any] | None:
    target = kb_id.strip().upper()
    for entry in load_errata(card_id=card_id):
        if str(entry.get("id", "")).upper() == target:
            return entry
    return None


def _resolve_repo_roots() -> dict[str, Path]:
    roots: dict[str, Path] = {}
    # 1. Discovered cngpu.yaml manifests
    for mf in discover_manifests():
        mpath = mf.get("manifest_path")
        repo = str(mf.get("repo", ""))
        name = str(mf.get("name", ""))
        if mpath:
            root = Path(mpath).resolve().parent
            if name:
                roots[name] = root
            if "github.com/" in repo:
                slug = repo.split("github.com/", 1)[1].rstrip("/")
                roots[slug] = root
    # 2. Editable s5000_opt / ppu_opt / s4000_opt installs
    for short_name, full_slug, pkg_name in (
        ("s5000-infra", "cngpu/s5000-infra", "s5000_opt"),
        ("zw810e-infra", "cngpu/zw810e-infra", "ppu_opt"),
        ("s4000-infra", "lx6800/s4000-infra", "s4000_opt"),
    ):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except Exception:
            spec = None
        if spec and spec.origin:
            root = Path(spec.origin).resolve().parent.parent
            roots.setdefault(short_name, root)
            roots.setdefault(full_slug, root)
    # 3. Standard S5000 workspace paths if present
    for key, cand in (
        ("cngpu/s5000-infra", Path("/workspace/s5000-infer-opt")),
    ):
        if cand.is_dir():
            roots.setdefault(key, cand)
    return roots


def _resolve_patches(apply_spec: dict[str, Any]) -> list[dict[str, Any]]:
    roots = _resolve_repo_roots()
    resolved: list[dict[str, Any]] = []
    for p in apply_spec.get("patches") or []:
        repo = str(p.get("repo", ""))
        rel = str(p.get("path", ""))
        target = str(p.get("target", ""))
        short = repo.split("/")[-1] if "/" in repo else repo
        root = roots.get(repo) or roots.get(short)
        local_path = (root / rel) if root else None
        exists = bool(local_path and local_path.is_file())
        resolved.append({
            "repo": repo,
            "path": rel,
            "target": target,
            "local_path": str(local_path) if exists else None,
            "available_locally": exists,
            "raw_url": f"https://raw.githubusercontent.com/{repo}/main/{rel}" if repo and rel else None,
        })
    return resolved


def _build_fix_env(apply_spec: dict[str, Any]) -> dict[str, str]:
    env_vars: dict[str, str] = {}
    for k, v in (apply_spec.get("env") or {}).items():
        env_vars[str(k)] = str(v)
    build_flags = [str(f) for f in (apply_spec.get("build_flags") or [])]
    if build_flags:
        joined = " ".join(shlex.quote(f) for f in build_flags)
        env_vars["CNGPU_FIX_BUILD_FLAGS"] = joined
        env_vars["CNGPU_PROBE_BUILD_FLAGS"] = joined
    return env_vars


def run_fix_show(backend: HardwareBackend, kb_id: str) -> AgentResponse:
    timer = Timer()
    entry = _lookup_entry(kb_id, card_id=getattr(backend, "card_id", "mtt_s5000"))
    if entry is None:
        return AgentResponse(
            command="fix show",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=f"Unknown KB ID: {kb_id}",
        )

    apply_spec = entry.get("apply") or {}
    env_vars = _build_fix_env(apply_spec)
    build_flags = [str(f) for f in (apply_spec.get("build_flags") or [])]
    patches = _resolve_patches(apply_spec)
    shell_exports = [f"export {k}={shlex.quote(v)}" for k, v in env_vars.items() if k != "CNGPU_PROBE_BUILD_FLAGS"]

    return AgentResponse(
        command="fix show",
        backend=backend.name,
        status="ok",
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=f"{entry['id']}: {len(env_vars)} env var(s), {len(build_flags)} build flag(s), {len(patches)} patch(es).",
        facts={
            "kb_id": entry["id"],
            "title": entry["title"],
            "fix_prose": entry["fix"],
            "env": apply_spec.get("env") or {},
            "build_flags": build_flags,
            "patches": patches,
            "shell_exports": shell_exports,
            "probe": entry.get("probe") or {},
        },
    )


def run_fix_apply(
    backend: HardwareBackend,
    kb_id: str,
    cmd: list[str],
    *,
    patch_target: Path | None = None,
    dry_run: bool = False,
    timeout_s: float = 300.0,
) -> AgentResponse:
    timer = Timer()
    entry = _lookup_entry(kb_id, card_id=getattr(backend, "card_id", "mtt_s5000"))
    if entry is None:
        return AgentResponse(
            command="fix apply",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=f"Unknown KB ID: {kb_id}",
        )

    apply_spec = entry.get("apply") or {}
    injected_env = _build_fix_env(apply_spec)
    patches = _resolve_patches(apply_spec)
    patch_results: list[dict[str, Any]] = []

    # Optional patch check / application against a target repo directory
    if patch_target is not None:
        if not patch_target.is_dir():
            return AgentResponse(
                command="fix apply",
                backend=backend.name,
                status="fail",
                exit_code=EXIT_ERROR,
                elapsed_ms=timer.elapsed_ms,
                summary=f"--patch-target is not a directory: {patch_target}",
            )
        if not patches:
            return AgentResponse(
                command="fix apply",
                backend=backend.name,
                status="fail",
                exit_code=EXIT_ERROR,
                elapsed_ms=timer.elapsed_ms,
                summary=f"{entry['id']} has no git patch defined; use env/build_flags instead.",
            )
        for p in patches:
            lp = p.get("local_path")
            if not lp:
                return AgentResponse(
                    command="fix apply",
                    backend=backend.name,
                    status="fail",
                    exit_code=EXIT_ERROR,
                    elapsed_ms=timer.elapsed_ms,
                    summary=f"Patch {p['path']} not found locally (install {p['repo']} or set CNGPU_MANIFEST_PATHS).",
                    facts={"patches": patches},
                )
            git_cmd = ["git", "-C", str(patch_target), "apply"]
            if dry_run:
                git_cmd.append("--check")
            git_cmd.append(lp)
            proc = subprocess.run(git_cmd, capture_output=True, text=True, timeout=30.0, check=False)
            patch_results.append({
                "patch": lp,
                "dry_run": dry_run,
                "returncode": proc.returncode,
                "stderr": truncate_text(proc.stderr, 600),
            })
            if proc.returncode != 0:
                return AgentResponse(
                    command="fix apply",
                    backend=backend.name,
                    status="fail",
                    exit_code=EXIT_ERROR,
                    elapsed_ms=timer.elapsed_ms,
                    summary=f"Patch {'check' if dry_run else 'apply'} failed for {p['path']} on {patch_target}.",
                    facts={"patch_results": patch_results},
                )

    if not cmd:
        exports = [f"export {k}={shlex.quote(v)}" for k, v in injected_env.items() if k != "CNGPU_PROBE_BUILD_FLAGS"]
        return AgentResponse(
            command="fix apply",
            backend=backend.name,
            status="ok",
            exit_code=EXIT_OK,
            elapsed_ms=timer.elapsed_ms,
            summary=f"Prepared fix for {entry['id']} ({len(injected_env)} env var(s), {len(patch_results)} patch op(s)).",
            facts={
                "kb_id": entry["id"],
                "dry_run": dry_run,
                "injected_env": injected_env,
                "shell_exports": exports,
                "patches": patches,
                "patch_results": patch_results,
            },
        )

    if dry_run:
        return AgentResponse(
            command="fix apply",
            backend=backend.name,
            status="ok",
            exit_code=EXIT_OK,
            elapsed_ms=timer.elapsed_ms,
            summary=f"[dry-run] Would run `{cmd[0]}` with {len(injected_env)} fix env var(s) for {entry['id']}.",
            facts={
                "kb_id": entry["id"],
                "dry_run": True,
                "cmd": cmd,
                "injected_env": injected_env,
                "patch_results": patch_results,
            },
        )

    run_env = os.environ.copy()
    run_env.update(injected_env)
    try:
        proc = subprocess.run(cmd, env=run_env, capture_output=True, text=True, timeout=timeout_s, check=False)
    except OSError as exc:
        return AgentResponse(
            command="fix apply",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=f"Failed to launch `{cmd[0]}`: {exc}",
        )
    except subprocess.TimeoutExpired:
        return AgentResponse(
            command="fix apply",
            backend=backend.name,
            status="fail",
            exit_code=124,
            elapsed_ms=timer.elapsed_ms,
            summary=f"Command timed out after {timeout_s}s with fix {entry['id']}.",
        )

    return AgentResponse(
        command="fix apply",
        backend=backend.name,
        status="ok" if proc.returncode == 0 else "fail",
        exit_code=EXIT_OK if proc.returncode == 0 else proc.returncode,
        elapsed_ms=timer.elapsed_ms,
        summary=f"Ran `{cmd[0]}` with fix {entry['id']}: exit_code={proc.returncode}.",
        facts={
            "kb_id": entry["id"],
            "cmd": cmd,
            "injected_env": injected_env,
            "returncode": proc.returncode,
            "stdout_tail": truncate_text(proc.stdout, 2000),
            "stderr_tail": truncate_text(proc.stderr, 2000),
            "patch_results": patch_results,
        },
    )


def run_fix_verify(backend: HardwareBackend, kb_id: str, *, skip_before: bool = False) -> AgentResponse:
    """Run an errata probe with its executable fix env/build_flags applied and check verdict == absent."""
    timer = Timer()
    entry = _lookup_entry(kb_id, card_id=getattr(backend, "card_id", "mtt_s5000"))
    if entry is None:
        return AgentResponse(
            command="fix verify",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=f"Unknown KB ID: {kb_id}",
        )

    before_res = None if skip_before else run_single_entry_probe(entry)

    apply_spec = entry.get("apply") or {}
    fix_env = _build_fix_env(apply_spec)
    saved: dict[str, str | None] = {k: os.environ.get(k) for k in fix_env}
    try:
        for k, v in fix_env.items():
            os.environ[k] = v
        after_res = run_single_entry_probe(entry)
    finally:
        for k, old_v in saved.items():
            if old_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_v

    if after_res.verdict == VERDICT_ABSENT:
        status = "ok"
        exit_code = EXIT_OK
    elif after_res.verdict == VERDICT_PRESENT:
        status = "fail"
        exit_code = EXIT_CHECK_FAIL
    else:
        status = "warn"
        exit_code = EXIT_OK

    before_txt = f"before={before_res.verdict} -> " if before_res else ""
    summary = f"Verify fix {entry['id']}: {before_txt}after={after_res.verdict} ({after_res.detail})."
    return AgentResponse(
        command="fix verify",
        backend=backend.name,
        status=status,
        exit_code=exit_code,
        elapsed_ms=timer.elapsed_ms,
        summary=summary,
        facts={
            "kb_id": entry["id"],
            "applied_env": fix_env,
            "before": before_res.to_dict() if before_res else None,
            "after": after_res.to_dict(),
            "verified_fixed": after_res.verdict == VERDICT_ABSENT,
        },
    )


def format_fix_human(resp: AgentResponse) -> str:
    f = resp.facts
    if not f:
        return f"[cngpu {resp.command}] status={resp.status}: {resp.summary}"
    lines = [f"[cngpu {resp.command}] {resp.summary}"]
    if resp.command == "fix show":
        lines.append(f"  Title : {f.get('title')}")
        lines.append(f"  Fix   : {f.get('fix_prose')}")
        if f.get("shell_exports"):
            lines.append("  Env   :")
            for exp in f["shell_exports"]:
                lines.append(f"    {exp}")
        if f.get("build_flags"):
            lines.append("  Flags : " + " ".join(f["build_flags"]))
        for p in f.get("patches", []):
            loc = p["local_path"] if p.get("available_locally") else p.get("raw_url")
            lines.append(f"  Patch : [{p['target']}] {p['path']} ({loc})")
    elif resp.command == "fix verify":
        if f.get("before"):
            lines.append(f"  Before: {f['before']['verdict']} — {f['before']['detail']}")
        if f.get("after"):
            lines.append(f"  After : {f['after']['verdict']} — {f['after']['detail']}")
    elif resp.command == "fix apply":
        if f.get("stdout_tail"):
            lines.append(f"  stdout: {f['stdout_tail']}")
        if f.get("stderr_tail"):
            lines.append(f"  stderr: {f['stderr_tail']}")
    return "\n".join(lines)
