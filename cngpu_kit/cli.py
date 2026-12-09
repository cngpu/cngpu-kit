"""Unified agent-native CLI entrypoint (`cngpu`)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

from . import __version__
from .backends import get_backend
from .commands.bench_ab import format_bench_ab_human, run_bench_ab
from .commands.doctor import format_doctor_human, run_doctor
from .commands.inspect_elf import format_inspect_elf_human, run_inspect_elf
from .commands.kb import (
    format_kb_human,
    run_catalog,
    run_kb_list,
    run_kb_match,
    run_kb_show,
)
from .commands.profile import format_profile_human, run_profile
from .commands.run import DEFAULT_LEASE_DIR, format_run_human, run_command_leased
from .schema import EXIT_ERROR, AgentResponse


def _parse_gpu_ids(raw: str) -> list[int]:
    ids: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if tok:
            ids.append(int(tok))
    if not ids:
        raise ValueError("Empty --gpu-ids")
    return ids


def _emit(resp: AgentResponse, *, as_json: bool, compact: bool, human_fn) -> int:
    if as_json:
        print(resp.to_json(compact=compact))
    else:
        print(human_fn(resp))
    return resp.exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cngpu",
        description="Agent-native GPU infrastructure CLI for Chinese domestic GPUs (MTT S5000 / MUSA 5.2+).",
    )
    parser.add_argument("--version", action="version", version=f"cngpu-kit {__version__}")
    parser.add_argument("--backend", default="auto", help="Hardware backend (default: auto -> musa_s5000)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON envelope")
    parser.add_argument("--compact", action="store_true", help="Compact single-line JSON (with --json)")

    sub = parser.add_subparsers(dest="command", required=True)

    # 1. doctor
    p_doc = sub.add_parser("doctor", help="Check GPUs, MUSA libs/driver attrs, peermem, RoCE, EGL, and ABI")
    p_doc.add_argument("--quick", action="store_true", help="Skip slower Python subprocess ABI probes")
    p_doc.add_argument("--require-gpu", action="store_true", help="Exit 2 if no GPU is detected")
    p_doc.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    # 2. run
    p_run = sub.add_parser("run", help="Run a command on leased idle GPU(s) with timeout watchdog & VRAM cleanup")
    p_run.add_argument("--gpus", type=int, default=0, help="Auto-lease N idle GPUs (isolated MUSA_VISIBLE_DEVICES)")
    p_run.add_argument("--gpu-ids", type=str, default=None, help="Explicit comma-separated GPU IDs to lease (e.g. 6,7)")
    p_run.add_argument("--allow-busy", action="store_true", help="Allow leasing GPUs with existing VRAM usage")
    p_run.add_argument("--timeout", type=float, default=600.0, help="Hard timeout in seconds (default: 600)")
    p_run.add_argument("--sample-interval", type=float, default=1.0, help="RSS/VRAM polling interval in seconds")
    p_run.add_argument("--clean-warp-cache", action="store_true", help="Run with fresh temporary WARP_CACHE_PATH")
    p_run.add_argument("--disable-egl", action="store_true", help="Set MUJOCO_GL=disable for headless robotics")
    p_run.add_argument("--cwd", type=str, default=None, help="Working directory for the command")
    p_run.add_argument("--lease-dir", type=Path, default=DEFAULT_LEASE_DIR, help="Directory for flock GPU leases")
    p_run.add_argument("--max-output-chars", type=int, default=2400, help="Truncate stdout/stderr tail to N chars")
    p_run.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")
    p_run.add_argument("cmd", nargs=argparse.REMAINDER, metavar="-- CMD [ARGS...]")

    # 3. profile
    p_prof = sub.add_parser("profile", help="Profile a PyTorch/MUSA script or summarize a Chrome trace JSON")
    p_prof.add_argument("--trace", type=Path, default=None, help="Summarize an existing Chrome/torch profiler JSON")
    p_prof.add_argument("--trace-out", type=Path, default=None, help="Write raw Chrome trace JSON to file")
    p_prof.add_argument("--top", type=int, default=15, help="Top-K GPU kernels to include (default: 15)")
    p_prof.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")
    p_prof.add_argument("script", nargs=argparse.REMAINDER, metavar="-- SCRIPT.PY [ARGS...]")

    # 4. inspect-elf
    p_elf = sub.add_parser("inspect-elf", help="Audit MUSA .mubin/.fatbin ELF register/spill & ABI hazards")
    p_elf.add_argument("paths", nargs="+", help="Binary file(s) or cache directory(ies) to scan")
    p_elf.add_argument("--llvm-nm", type=str, default=None, help="Path to llvm-nm binary")
    p_elf.add_argument("--strict", action="store_true", help="Exit 4 if any critical ABI/reg240+spill hazard is found")
    p_elf.add_argument("--spill-warn-bytes", type=int, default=512, help="Warn threshold for private_memory_size")
    p_elf.add_argument("--reg-crit-threshold", type=int, default=240, help="Critical temp_reg_count with spill > 0")
    p_elf.add_argument("--top", type=int, default=15, help="Top-K highest-spill kernels to display")
    p_elf.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    # 5. bench-ab
    p_ab = sub.add_parser("bench-ab", help="Run warm-cache interleaved A/B benchmarks (baseline vs candidate)")
    p_ab.add_argument("--baseline", required=True, help="Baseline command string")
    p_ab.add_argument("--candidate", required=True, help="Candidate command string")
    p_ab.add_argument("--warmup", type=int, default=1, help="Warmup pairs to discard (default: 1)")
    p_ab.add_argument("--iters", type=int, default=5, help="Measured interleaved pairs (default: 5)")
    p_ab.add_argument("--timeout", type=float, default=300.0, help="Per-run timeout in seconds")
    p_ab.add_argument("--metric-regex", type=str, default=None, help="Regex with 1 numeric capture group")
    p_ab.add_argument("--higher-is-better", action="store_true", help="Treat larger metric as faster (e.g. FPS, tok/s)")
    p_ab.add_argument("--gpu-ids", type=str, default=None, help="Comma-separated GPU IDs to lease for MUSA_VISIBLE_DEVICES")
    p_ab.add_argument("--allow-busy", action="store_true", help="Allow leasing GPUs with existing VRAM usage")
    p_ab.add_argument("--lease-dir", type=Path, default=DEFAULT_LEASE_DIR, help="Directory for flock GPU leases")
    p_ab.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    # 6. kb
    p_kb = sub.add_parser("kb", help="Query verified MTT S5000 6-repo Errata & Fix Knowledge Base")
    p_kb.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")
    kb_sub = p_kb.add_subparsers(dest="kb_cmd", required=True)

    p_kbl = kb_sub.add_parser("list", help="List all verified KB entries")
    p_kbl.add_argument("--tag", type=str, default=None, help="Filter by tag (e.g. mcc, vllm, warp, rdma, fp4)")
    p_kbl.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    p_kbs = kb_sub.add_parser("show", help="Show full details of a KB entry by ID")
    p_kbs.add_argument("kb_id", help="KB ID (e.g. S5000-MCC-004)")
    p_kbs.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    p_kbm = kb_sub.add_parser("match", help="Match error text or stderr log against known S5000 errata")
    p_kbm.add_argument("text", nargs="?", default="", help="Optional positional error string or keyword")
    p_kbm.add_argument("--query", type=str, default="", help="Symptom, error string, or keyword")
    p_kbm.add_argument("--stderr-file", type=Path, default=None, help="Read tail of an error log file")
    p_kbm.add_argument("--tag", type=str, default=None, help="Restrict search to a specific tag")
    p_kbm.add_argument("--limit", type=int, default=5, help="Maximum matches to return")
    p_kbm.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    # 7. catalog
    p_cat = sub.add_parser("catalog", help="List verified S5000 open-source repos on cngpu.org")
    p_cat.add_argument("--scope", type=str, default=None, help="Filter by domain scope")
    p_cat.add_argument("--framework", type=str, default=None, help="Filter by framework")
    p_cat.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "as_json", False))
    compact = bool(getattr(args, "compact", False))

    try:
        backend = get_backend(args.backend)
    except ValueError as exc:
        resp = AgentResponse(command="init", status="fail", exit_code=EXIT_ERROR, summary=str(exc))
        return _emit(resp, as_json=as_json, compact=compact, human_fn=lambda r: r.summary)

    if args.command == "doctor":
        resp = run_doctor(backend, quick=args.quick, require_gpu=args.require_gpu)
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_doctor_human)

    if args.command == "run":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        try:
            gpu_ids = _parse_gpu_ids(args.gpu_ids) if args.gpu_ids is not None else None
        except ValueError as exc:
            resp = AgentResponse(command="run", backend=backend.name, status="fail", exit_code=EXIT_ERROR, summary=f"Invalid --gpu-ids: {exc}")
            return _emit(resp, as_json=as_json, compact=compact, human_fn=format_run_human)
        resp = run_command_leased(
            backend,
            cmd,
            num_gpus=args.gpus,
            gpu_ids=gpu_ids,
            allow_busy=args.allow_busy,
            timeout_s=args.timeout,
            sample_interval_s=args.sample_interval,
            clean_warp_cache=args.clean_warp_cache,
            disable_egl=args.disable_egl,
            cwd=args.cwd,
            lease_dir=args.lease_dir,
            max_output_chars=args.max_output_chars,
        )
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_run_human)

    if args.command == "profile":
        script_tokens = list(args.script)
        if script_tokens and script_tokens[0] == "--":
            script_tokens = script_tokens[1:]
        script_path = Path(script_tokens[0]) if script_tokens else None
        script_args = script_tokens[1:] if len(script_tokens) > 1 else []
        resp = run_profile(
            backend,
            trace_file=args.trace,
            script_path=script_path,
            script_args=script_args,
            top_k=args.top,
            trace_out=args.trace_out,
        )
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_profile_human)

    if args.command == "inspect-elf":
        resp = run_inspect_elf(
            backend,
            args.paths,
            llvm_nm=args.llvm_nm,
            strict=args.strict,
            spill_warn_bytes=args.spill_warn_bytes,
            reg_crit_threshold=args.reg_crit_threshold,
            top_k=args.top,
        )
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_inspect_elf_human)

    if args.command == "bench-ab":
        try:
            gpu_ids = _parse_gpu_ids(args.gpu_ids) if args.gpu_ids is not None else None
        except ValueError as exc:
            resp = AgentResponse(command="bench-ab", backend=backend.name, status="fail", exit_code=EXIT_ERROR, summary=f"Invalid --gpu-ids: {exc}")
            return _emit(resp, as_json=as_json, compact=compact, human_fn=format_bench_ab_human)
        resp = run_bench_ab(
            backend,
            args.baseline,
            args.candidate,
            warmup=args.warmup,
            iters=args.iters,
            timeout_s=args.timeout,
            metric_regex=args.metric_regex,
            higher_is_better=args.higher_is_better,
            gpu_ids=gpu_ids,
            allow_busy=args.allow_busy,
            lease_dir=args.lease_dir,
        )
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_bench_ab_human)

    if args.command == "kb":
        if args.kb_cmd == "list":
            resp = run_kb_list(backend, tag=args.tag)
        elif args.kb_cmd == "show":
            resp = run_kb_show(backend, args.kb_id)
        else:
            combined_query = " ".join(x for x in (args.text, args.query) if x).strip()
            resp = run_kb_match(
                backend,
                query=combined_query,
                stderr_file=args.stderr_file,
                tag=args.tag,
                limit=args.limit,
            )
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_kb_human)

    if args.command == "catalog":
        resp = run_catalog(backend, scope=args.scope, framework=args.framework)
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_kb_human)

    return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
