"""`cngpu opt`: runtime integration for s5000-infra (`s5000_opt`) hooks and MUSA graph budgeting."""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
from pathlib import Path
import site
import sys
from typing import Any

from ..backends.base import HardwareBackend
from ..schema import EXIT_ENV_FAIL, EXIT_ERROR, EXIT_OK, AgentResponse, Timer

_OPT_ENV_KEYS = (
    "S5000_OPT_ENABLE",
    "S5000_OPT_VERBOSE",
    "S5000_OPT_DISABLE_MOE",
    "S5000_OPT_DISABLE_KVIO",
    "S5000_OPT_DISABLE_GRAPH_BUDGET",
    "S5000_OPT_DISABLE_VMM_SLEEP",
    "S5000_OPT_DISABLE_SGLANG",
    "S5000_OPT_DISABLE_VEOMNI",
    "S5000_OPT_DISABLE_AR_RMS_FIX",
    "S5000_OPT_DISABLE_DEEPGEMM_FUSION",
    "S5000_OPT_DISABLE_POSTGRAD_FUSION",
    "S5000_OPT_DISABLE_GROUPED_TOPK",
    "S5000_OPT_DISABLE_SILU_MUSA_LARGE",
    "S5000_OPT_SGLANG_GRAPH_BUDGET",
    "S5000_OPT_SGLANG_HICACHE",
    "S5000_OPT_SGLANG_MOONCAKE",
    "VLLM_MUSA_AUTO_GRAPH_BUDGET",
    "VLLM_MUSA_FORCE_GRAPH_BUDGET",
    "VLLM_MUSA_GRAPH_CAP",
    "VLLM_MUSA_PREFER_FULL_DECODE_ONLY",
)

_DISABLE_FLAG_MAP = {
    "moe": "S5000_OPT_DISABLE_MOE",
    "kvio": "S5000_OPT_DISABLE_KVIO",
    "graph_budget": "S5000_OPT_DISABLE_GRAPH_BUDGET",
    "vmm_sleep": "S5000_OPT_DISABLE_VMM_SLEEP",
    "sglang": "S5000_OPT_DISABLE_SGLANG",
    "veomni": "S5000_OPT_DISABLE_VEOMNI",
    "ar_rms_fix": "S5000_OPT_DISABLE_AR_RMS_FIX",
    "deepgemm_fusion": "S5000_OPT_DISABLE_DEEPGEMM_FUSION",
    "postgrad_fusion": "S5000_OPT_DISABLE_POSTGRAD_FUSION",
    "grouped_topk": "S5000_OPT_DISABLE_GROUPED_TOPK",
}

_FALLBACK_SAFE_CAP = 1750
_FALLBACK_LADDER = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]


def _find_s5000_opt_spec() -> dict[str, Any]:
    spec = importlib.util.find_spec("s5000_opt")
    if spec is None:
        return {"installed": False, "origin": None, "repo_root": None}
    origin = spec.origin
    repo_root = str(Path(origin).resolve().parent.parent) if origin else None
    return {"installed": True, "origin": origin, "repo_root": repo_root}


def _find_pth_hooks() -> list[str]:
    found: list[str] = []
    dirs: list[str] = []
    try:
        dirs.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        us = site.getusersitepackages()
        if isinstance(us, str):
            dirs.append(us)
    except Exception:
        pass
    for d in dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        for cand in sorted(p.glob("*s5000*.pth")):
            found.append(str(cand))
        sc = p / "sitecustomize.py"
        if sc.is_file():
            try:
                if "s5000_opt" in sc.read_text(encoding="utf-8", errors="ignore"):
                    found.append(str(sc))
            except OSError:
                pass
    return found


def _plan_graph_budget(
    num_hidden_layers: int,
    max_num_seqs: int = 512,
    prefer_full_decode_only: bool = True,
    safe_cap: int = _FALLBACK_SAFE_CAP,
) -> dict[str, Any]:
    try:
        import s5000_opt.graph_budget as gb

        mode, sizes = gb.plan_musa_cudagraph_config(
            num_hidden_layers=num_hidden_layers,
            max_num_seqs=max_num_seqs,
            prefer_full_decode_only=prefer_full_decode_only,
            safe_cap=safe_cap,
        )
        est = gb.estimate_musa_graphs(mode, num_hidden_layers, len(sizes))
        provider = "s5000_opt"
    except ImportError:
        if num_hidden_layers < 0 or max_num_seqs < 1 or safe_cap < 1:
            raise ValueError("num_hidden_layers >= 0, max_num_seqs >= 1, safe_cap >= 1 required")
        ladder = [s for s in _FALLBACK_LADDER if s <= max_num_seqs] or [1]
        if prefer_full_decode_only or (safe_cap // (num_hidden_layers + 1)) < 1:
            mode = "FULL_DECODE_ONLY"
            max_sizes = safe_cap
        else:
            mode = "FULL_AND_PIECEWISE"
            max_sizes = safe_cap // (num_hidden_layers + 1)
        if len(ladder) <= max_sizes:
            sizes = list(ladder)
        elif max_sizes == 1:
            sizes = [ladder[0]]
        else:
            idxs = sorted({0, len(ladder) - 1} | {int(round(i * (len(ladder) - 1) / (max_sizes - 1))) for i in range(max_sizes)})
            sizes = [ladder[i] for i in idxs][:max_sizes]
        est = len(sizes) if mode == "FULL_DECODE_ONLY" else (num_hidden_layers + 1) * len(sizes)
        provider = "builtin"

    default_piecewise_51 = (num_hidden_layers + 1) * 51
    compilation_cfg = {
        "cudagraph_mode": mode,
        "cudagraph_capture_sizes": sizes,
    }
    return {
        "provider": provider,
        "num_hidden_layers": num_hidden_layers,
        "max_num_seqs": max_num_seqs,
        "safe_cap": safe_cap,
        "cudagraph_mode": mode,
        "capture_sizes": sizes,
        "num_capture_sizes": len(sizes),
        "estimated_live_graphs": est,
        "default_51_piecewise_graphs": default_piecewise_51,
        "would_overflow_1900_default": default_piecewise_51 > 1900,
        "vllm_compilation_config": json.dumps(compilation_cfg, separators=(",", ":")),
    }


def run_opt_status(backend: HardwareBackend) -> AgentResponse:
    timer = Timer()
    pkg = _find_s5000_opt_spec()
    env_state = {k: os.environ.get(k) for k in _OPT_ENV_KEYS if os.environ.get(k) is not None}
    hooks = _find_pth_hooks()
    activated = False
    meta_finder_active = False

    if pkg["installed"]:
        try:
            import s5000_opt.bootstrap as bs

            activated = bool(getattr(bs, "_ACTIVATED", False))
            meta_finder_active = any(type(f).__name__ == "_S5000ImportFinder" for f in sys.meta_path)
        except Exception:
            pass

    anomalies: list[dict[str, Any]] = []
    next_actions: list[str] = []
    if not pkg["installed"]:
        anomalies.append({
            "severity": "warn",
            "code": "S5000_OPT_NOT_INSTALLED",
            "message": "s5000_opt (cngpu/s5000-infra) is not importable in the current Python environment.",
        })
        next_actions.append("Install cngpu/s5000-infra (`pip install -e /path/to/s5000-infra`) to unlock vLLM/SGLang runtime patches & full doctor/profiler.")
    elif os.environ.get("S5000_OPT_ENABLE") != "1":
        anomalies.append({
            "severity": "info",
            "code": "S5000_OPT_DISABLED",
            "message": "s5000_opt is installed but S5000_OPT_ENABLE is not set to 1.",
        })
        next_actions.append('Run `eval "$(cngpu opt enable)"` or set S5000_OPT_ENABLE=1 before launching vLLM/SGLang.')

    status = "warn" if any(a["severity"] == "warn" for a in anomalies) else "ok"
    summary = (
        f"s5000_opt={'installed' if pkg['installed'] else 'not_installed'}, "
        f"S5000_OPT_ENABLE={os.environ.get('S5000_OPT_ENABLE') or 'unset'}, "
        f"activated={activated}, auto_hooks={len(hooks)}."
    )
    return AgentResponse(
        command="opt status",
        backend=backend.name,
        status=status,
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=summary,
        facts={
            "s5000_opt": pkg,
            "enabled_in_env": os.environ.get("S5000_OPT_ENABLE") == "1",
            "bootstrap_activated": activated,
            "meta_path_finder_registered": meta_finder_active,
            "auto_hooks": hooks,
            "active_env": env_state,
        },
        anomalies=anomalies,
        next_actions=next_actions,
    )


def run_opt_check(backend: HardwareBackend) -> AgentResponse:
    """Verify s5000_opt bootstrap activation and core patch modules load cleanly."""
    timer = Timer()
    pkg = _find_s5000_opt_spec()
    if not pkg["installed"]:
        return AgentResponse(
            command="opt check",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ENV_FAIL,
            elapsed_ms=timer.elapsed_ms,
            summary="s5000_opt is not importable in this Python environment.",
            facts={"s5000_opt": pkg},
            anomalies=[{
                "severity": "error",
                "code": "S5000_OPT_NOT_INSTALLED",
                "message": "Cannot activate s5000_opt runtime patches: package not found.",
            }],
            next_actions=["Install cngpu/s5000-infra (`pip install -e /path/to/s5000-infra --no-deps --no-build-isolation`)."],
        )

    modules_checked: dict[str, dict[str, Any]] = {}
    anomalies: list[dict[str, Any]] = []
    for mod_name in (
        "s5000_opt.bootstrap",
        "s5000_opt.graph_budget",
        "s5000_opt.doctor",
        "s5000_opt.profiler",
        "s5000_opt.vllm_patch",
        "s5000_opt.sglang_patch",
        "s5000_opt.veomni_patch",
    ):
        try:
            importlib.import_module(mod_name)
            modules_checked[mod_name] = {"status": "ok"}
        except Exception as exc:
            modules_checked[mod_name] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
            anomalies.append({
                "severity": "error",
                "code": "S5000_OPT_MODULE_IMPORT_FAILED",
                "message": f"Failed to import {mod_name}: {exc}",
            })

    prev_enable = os.environ.get("S5000_OPT_ENABLE")
    activated = False
    finder_installed = False
    try:
        os.environ["S5000_OPT_ENABLE"] = "1"
        import s5000_opt.bootstrap as bs

        activated = bool(bs.activate())
        finder_installed = any(type(f).__name__ == "_S5000ImportFinder" for f in sys.meta_path)
    except Exception as exc:
        anomalies.append({
            "severity": "error",
            "code": "S5000_OPT_ACTIVATE_FAILED",
            "message": f"s5000_opt.bootstrap.activate() raised {type(exc).__name__}: {exc}",
        })
    finally:
        if prev_enable is None:
            os.environ.pop("S5000_OPT_ENABLE", None)
        else:
            os.environ["S5000_OPT_ENABLE"] = prev_enable

    hooks = _find_pth_hooks()
    if not hooks:
        anomalies.append({
            "severity": "info",
            "code": "S5000_OPT_NO_PTH_HOOK",
            "message": "No .pth/sitecustomize hook found in site-packages; subprocesses need PYTHONPATH or editable install of s5000-infra to auto-activate on S5000_OPT_ENABLE=1.",
        })

    has_error = any(a["severity"] == "error" for a in anomalies) or not (activated and finder_installed)
    status = "fail" if has_error else "ok"
    exit_code = EXIT_ENV_FAIL if has_error else EXIT_OK
    summary = (
        f"s5000_opt check {'PASSED' if not has_error else 'FAILED'}: "
        f"activated={activated}, finder={finder_installed}, "
        f"modules_ok={sum(1 for v in modules_checked.values() if v['status'] == 'ok')}/{len(modules_checked)}."
    )
    return AgentResponse(
        command="opt check",
        backend=backend.name,
        status=status,
        exit_code=exit_code,
        elapsed_ms=timer.elapsed_ms,
        summary=summary,
        facts={
            "s5000_opt": pkg,
            "activated": activated,
            "meta_path_finder_registered": finder_installed,
            "auto_hooks": hooks,
            "modules": modules_checked,
        },
        anomalies=anomalies,
    )


def run_opt_enable(
    backend: HardwareBackend,
    *,
    num_hidden_layers: int | None = None,
    max_num_seqs: int = 512,
    piecewise: bool = False,
    safe_cap: int = _FALLBACK_SAFE_CAP,
    disable: list[str] | None = None,
    verbose: bool = False,
) -> AgentResponse:
    timer = Timer()
    pkg = _find_s5000_opt_spec()
    env: dict[str, str] = {"S5000_OPT_ENABLE": "1"}
    if verbose:
        env["S5000_OPT_VERBOSE"] = "1"

    graph_plan: dict[str, Any] | None = None
    if num_hidden_layers is not None:
        try:
            graph_plan = _plan_graph_budget(
                num_hidden_layers=num_hidden_layers,
                max_num_seqs=max_num_seqs,
                prefer_full_decode_only=not piecewise,
                safe_cap=safe_cap,
            )
        except ValueError as exc:
            return AgentResponse(
                command="opt enable",
                backend=backend.name,
                status="fail",
                exit_code=EXIT_ERROR,
                elapsed_ms=timer.elapsed_ms,
                summary=str(exc),
            )
        env["VLLM_MUSA_AUTO_GRAPH_BUDGET"] = "1"
        env["VLLM_MUSA_GRAPH_CAP"] = str(safe_cap)
        env["VLLM_MUSA_PREFER_FULL_DECODE_ONLY"] = "0" if piecewise else "1"

    for raw in disable or []:
        key = raw.strip().lower()
        if key not in _DISABLE_FLAG_MAP:
            return AgentResponse(
                command="opt enable",
                backend=backend.name,
                status="fail",
                exit_code=EXIT_ERROR,
                elapsed_ms=timer.elapsed_ms,
                summary=f"Unknown --disable subsystem {raw!r}. Valid: {sorted(_DISABLE_FLAG_MAP)}",
            )
        env[_DISABLE_FLAG_MAP[key]] = "1"

    exports = [f"export {k}={v}" for k, v in env.items()]
    anomalies: list[dict[str, Any]] = []
    if not pkg["installed"]:
        anomalies.append({
            "severity": "warn",
            "code": "S5000_OPT_NOT_INSTALLED",
            "message": "Generated env vars, but s5000_opt is not currently importable in this Python environment.",
        })

    return AgentResponse(
        command="opt enable",
        backend=backend.name,
        status="warn" if anomalies else "ok",
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=f"Prepared {len(env)} s5000_opt runtime export(s) (installed={pkg['installed']}).",
        facts={
            "s5000_opt_installed": pkg["installed"],
            "env": env,
            "shell_exports": exports,
            "graph_plan": graph_plan,
        },
        anomalies=anomalies,
    )


def run_opt_graph_budget(
    backend: HardwareBackend,
    *,
    num_hidden_layers: int,
    max_num_seqs: int = 512,
    piecewise: bool = False,
    safe_cap: int = _FALLBACK_SAFE_CAP,
) -> AgentResponse:
    timer = Timer()
    try:
        plan = _plan_graph_budget(
            num_hidden_layers=num_hidden_layers,
            max_num_seqs=max_num_seqs,
            prefer_full_decode_only=not piecewise,
            safe_cap=safe_cap,
        )
    except ValueError as exc:
        return AgentResponse(
            command="opt graph-budget",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=str(exc),
        )

    summary = (
        f"Graph budget ({plan['provider']}): {num_hidden_layers}L -> {plan['cudagraph_mode']} "
        f"with {plan['num_capture_sizes']} capture sizes ({plan['estimated_live_graphs']} <= {safe_cap} cap; "
        f"default 51-size piecewise would use {plan['default_51_piecewise_graphs']})."
    )
    return AgentResponse(
        command="opt graph-budget",
        backend=backend.name,
        status="ok",
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=summary,
        facts=plan,
    )


def format_opt_human(resp: AgentResponse) -> str:
    f = resp.facts
    if resp.command == "opt enable" and f.get("shell_exports"):
        return "\n".join(f["shell_exports"])
    lines = [f"[cngpu {resp.command}] status={resp.status}: {resp.summary}"]
    if resp.command == "opt graph-budget" and f:
        lines.append(f"  Mode          : {f.get('cudagraph_mode')} ({f.get('estimated_live_graphs')} live graphs <= {f.get('safe_cap')})")
        lines.append(f"  Capture sizes : {f.get('capture_sizes')}")
        lines.append(f"  vLLM config   : --compilation-config '{f.get('vllm_compilation_config')}'")
    elif resp.command == "opt check" and f.get("modules"):
        for mod, info in f["modules"].items():
            lines.append(f"  - {mod:<26} {info['status']}" + (f" ({info['error']})" if info.get("error") else ""))
    elif resp.command == "opt status" and f:
        lines.append(f"  Installed     : {f.get('s5000_opt', {}).get('installed')} ({f.get('s5000_opt', {}).get('origin')})")
        lines.append(f"  Active env    : {f.get('active_env') or '(none)'}")
    if resp.anomalies:
        for a in resp.anomalies:
            lines.append(f"  [{a['severity'].upper()}] {a['code']}: {a['message']}")
    return "\n".join(lines)
