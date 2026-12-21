"""Unified agent-native CLI entrypoint (`cngpu`)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import traceback

from . import __version__
from .backends import get_backend
from .commands.bench_ab import format_bench_ab_human, run_bench_ab
from .commands.cap import format_cap_human, run_cap_check, run_cap_search, run_cap_show
from .commands.data_cmd import format_data_human, run_data_status, run_data_update
from .commands.doctor import format_doctor_human, run_doctor
from .commands.fix import format_fix_human, run_fix_apply, run_fix_show, run_fix_verify
from .commands.guard import format_guard_human, run_guard, run_guard_list
from .commands.inspect_elf import format_inspect_elf_human, run_inspect_elf
from .commands.kb import (
    format_kb_human,
    run_catalog,
    run_kb_list,
    run_kb_match,
    run_kb_show,
)
from .commands.opt import (
    format_opt_human,
    run_opt_check,
    run_opt_enable,
    run_opt_graph_budget,
    run_opt_status,
)
from .commands.profile import format_profile_human, run_profile
from .commands.roofline import format_roofline_human, run_roofline
from .commands.run import DEFAULT_LEASE_DIR, format_run_human, run_command_leased
from .commands.selftest import format_selftest_human, run_selftest
from .commands.verify_media import format_verify_media_human, run_verify_media
from .schema import EXIT_ERROR, AgentResponse, truncate_text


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
    parser.add_argument("--card", "--backend", dest="backend", default="auto", help="Target GPU card/backend (auto | mtt-s5000 | mtt-s4000 | thead-zhenwu-810e | dcu-z100 | dcu-k500sm-ai | ascend-910a)")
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
    p_run.add_argument("--sample-interval", type=float, default=5.0, help="RSS/VRAM polling interval in seconds (default: 5)")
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
    p_cat = sub.add_parser("catalog", help="List verified S5000 open-source repos (aggregating cngpu.yaml manifests)")
    p_cat.add_argument("--scope", type=str, default=None, help="Filter by domain scope")
    p_cat.add_argument("--framework", type=str, default=None, help="Filter by framework")
    p_cat.add_argument("--manifest-dir", type=Path, action="append", default=None, help="Additional directory/file to scan for cngpu.yaml")
    p_cat.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    # 8. opt (delegates to s5000_opt / s5000-infra runtime capabilities)
    p_opt = sub.add_parser("opt", help="Inspect, verify, and configure s5000-infra (s5000_opt) runtime optimizations")
    p_opt.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")
    opt_sub = p_opt.add_subparsers(dest="opt_cmd", required=True)

    p_os = opt_sub.add_parser("status", help="Show s5000_opt installation, hooks, and active env toggles")
    p_os.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    p_oc = opt_sub.add_parser("check", help="Verify s5000_opt bootstrap activation and vLLM/SGLang patch imports")
    p_oc.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    p_oe = opt_sub.add_parser("enable", help="Emit shell exports or JSON env to enable S5000_OPT_ENABLE=1 & graph budget")
    p_oe.add_argument("--layers", type=int, default=None, help="Model hidden layer count to auto-configure MUSA graph budget")
    p_oe.add_argument("--max-seqs", type=int, default=512, help="max_num_seqs for graph capture ladder (default: 512)")
    p_oe.add_argument("--piecewise", action="store_true", help="Prefer FULL_AND_PIECEWISE instead of FULL_DECODE_ONLY")
    p_oe.add_argument("--safe-cap", type=int, default=1750, help="Live MUSA graph cap (default: 1750)")
    p_oe.add_argument("--disable", action="append", default=None, help="Subsystem to disable (repeatable, e.g. --disable kvio)")
    p_oe.add_argument("--verbose", action="store_true", help="Set S5000_OPT_VERBOSE=1")
    p_oe.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    p_og = opt_sub.add_parser("graph-budget", help="Plan rotation-free MUSA Graph capture sizes via s5000_opt.graph_budget")
    p_og.add_argument("--layers", type=int, required=True, help="Model num_hidden_layers (e.g. 48 for Qwen3-30B, 61 for DeepSeek-V3)")
    p_og.add_argument("--max-seqs", type=int, default=512, help="max_num_seqs (default: 512)")
    p_og.add_argument("--piecewise", action="store_true", help="Prefer FULL_AND_PIECEWISE instead of FULL_DECODE_ONLY")
    p_og.add_argument("--safe-cap", type=int, default=1750, help="Safe live graph executable cap (default: 1750)")
    p_og.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    # 9. verify-media
    p_vm = sub.add_parser("verify-media", help="Programmatically validate headless PNG/MP4/GIF renders & rollout videos")
    p_vm.add_argument("paths", nargs="+", help="Media file path(s) to verify")
    p_vm.add_argument("--min-frames", type=int, default=2, help="Minimum frames required for video/GIF (default: 2)")
    p_vm.add_argument("--allow-non-yuv420p", action="store_true", help="Do not warn on non-yuv420p MP4 pixel formats")
    p_vm.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    # 10. selftest (executable errata version matrix)
    p_st = sub.add_parser("selftest", help="Run executable errata probes and emit a 4-state SDK version matrix")
    p_st.add_argument("--suite", action="append", default=None, help="Filter suite (static|mcc|runtime|all, repeatable)")
    p_st.add_argument("--id", action="append", dest="kb_ids", default=None, help="Run specific errata ID(s) (repeatable)")
    p_st.add_argument("--out", type=Path, default=None, help="Save baseline version matrix JSON snapshot to file")
    p_st.add_argument("--diff", type=Path, default=None, help="Compare current matrix against a baseline JSON snapshot")
    p_st.add_argument("--fail-on-regression", action="store_true", help="Exit 3 if any errata regressed (absent -> present)")
    p_st.add_argument("--experimental", action="store_true", help="Also run uncalibrated experimental probes in a separate block (excluded from main counts)")
    p_st.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    # 11. fix (executable remediation)
    p_fix = sub.add_parser("fix", help="Show, apply, or verify executable errata fixes (env, build flags, patches)")
    p_fix.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")
    fix_sub = p_fix.add_subparsers(dest="fix_cmd", required=True)

    p_fs = fix_sub.add_parser("show", help="Show executable env vars, build flags, and patches for a KB ID")
    p_fs.add_argument("kb_id", help="KB ID (e.g. S5000-MCC-004)")
    p_fs.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    p_fa = fix_sub.add_parser("apply", help="Apply a KB fix (inject env/flags around a command, or apply git patch)")
    p_fa.add_argument("kb_id", help="KB ID (e.g. S5000-LLM-001)")
    p_fa.add_argument("--patch-target", type=Path, default=None, help="Optional git repo path to apply/check patch against")
    p_fa.add_argument("--dry-run", action="store_true", help="Preview env/command or run git apply --check only")
    p_fa.add_argument("--timeout", type=float, default=300.0, help="Command timeout in seconds (default: 300)")
    p_fa.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")
    p_fa.add_argument("cmd", nargs="*", metavar="-- CMD [ARGS...]")

    p_fv = fix_sub.add_parser("verify", help="Run the errata probe with its fix applied and verify verdict flips to absent")
    p_fv.add_argument("kb_id", help="KB ID (e.g. S5000-MCC-001)")
    p_fv.add_argument("--skip-before", action="store_true", help="Skip baseline pre-check and only run with fix applied")
    p_fv.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    # 12. cap (per-card reusable capabilities & wheels)
    p_cap = sub.add_parser("cap", help="Discover and check reusable kernels, wheels, and stacks for the current GPU card")
    p_cap.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")
    cap_sub = p_cap.add_subparsers(dest="cap_cmd", required=True)

    p_cs = cap_sub.add_parser("search", help="Search reusable capabilities by keyword or task tag")
    p_cs.add_argument("query", nargs="?", default="", help="Optional keyword (e.g. 'batch camera', 'fp8', 'kv offload')")
    p_cs.add_argument("--task", type=str, default=None, help="Filter by task tag (e.g. moe, gemm, vision, attention, rl)")
    p_cs.add_argument("--installed", action="store_true", help="Only show capabilities available in the current environment")
    p_cs.add_argument("--manifest-dir", type=Path, action="append", default=None, help="Additional directory/file to scan for cngpu.yaml")
    p_cs.add_argument("--limit", type=int, default=20, help="Maximum capabilities to return")
    p_cs.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    p_cshow = cap_sub.add_parser("show", help="Show install command, minimal code snippet, and verify command for a capability")
    p_cshow.add_argument("cap_id", help="Capability ID (e.g. s5000-batch-camera, s5000-fp8-gemm)")
    p_cshow.add_argument("--manifest-dir", type=Path, action="append", default=None, help="Additional directory/file to scan for cngpu.yaml")
    p_cshow.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    p_cchk = cap_sub.add_parser("check", help="Verify whether a capability is importable or locally ready in this environment")
    p_cchk.add_argument("cap_id", help="Capability ID (e.g. s5000-moe-fusion, s5000-warp-wheel)")
    p_cchk.add_argument("--manifest-dir", type=Path, action="append", default=None, help="Additional directory/file to scan for cngpu.yaml")
    p_cchk.add_argument("--with-guard", action="store_true", help="Also run linked performance baseline guard(s) if capability is ready")
    p_cchk.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    # 13. guard (calibrated performance & accuracy regression gate)
    p_grd = sub.add_parser("guard", help="Calibrated performance & accuracy regression gate backed by verified baselines")
    p_grd.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")
    grd_sub = p_grd.add_subparsers(dest="guard_cmd", required=True)

    p_gl = grd_sub.add_parser("list", help="List configured performance regression guards for the current card")
    p_gl.add_argument("--cap", type=str, default=None, help="Filter guards linked to a capability ID")
    p_gl.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    p_gr = grd_sub.add_parser("run", help="Run calibrated performance & accuracy regression guards")
    p_gr.add_argument("--id", dest="guard_ids", action="append", default=None, help="Specific guard ID(s) to run")
    p_gr.add_argument("--cap", type=str, default=None, help="Run guard(s) linked to a capability ID")
    p_gr.add_argument("--degraded", action="store_true", help="Run known degraded configuration to calibrate/verify regression sensitivity")
    p_gr.add_argument("--timeout", type=float, default=None, help="Override per-guard timeout seconds")
    p_gr.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    # 14. data (cngpu-data snapshot status & sync)
    p_data = sub.add_parser("data", help="Inspect or update the synced cngpu/cngpu-data knowledge snapshot")
    p_data.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")
    data_sub = p_data.add_subparsers(dest="data_cmd", required=True)

    p_ds = data_sub.add_parser("status", help="Show active cngpu-data snapshot version, commit, and counts")
    p_ds.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    p_du = data_sub.add_parser("update", help="Download latest cngpu/cngpu-data snapshot into local user cache")
    p_du.add_argument("--ref", default="main", help="Git ref/tag/SHA in cngpu/cngpu-data (default: main)")
    p_du.add_argument("--source", type=Path, default=None, help="Optional local cngpu-data directory (for offline sync/testing)")
    p_du.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS, help="Emit structured JSON envelope")

    # 15. roofline
    p_roof = sub.add_parser("roofline", help="Measure accelerator bandwidth, GEMM, launch and transfer costs")
    p_roof.add_argument("--quick", action="store_true", help="Use fewer sizes, shapes and repetitions")
    p_roof.add_argument("--device", choices=("auto", "musa", "cuda", "npu", "mlu"), default="auto",
                        help="PyTorch device type (auto tries musa, npu, mlu, cuda)")
    p_roof.add_argument("--gpu", type=int, default=0, help="Visible device index (default: 0)")
    p_roof.add_argument("--timeout", type=float, default=180, help="Worker timeout in seconds (default: 180)")
    p_roof.add_argument("--out", type=Path, help="Write the full JSON envelope to FILE", metavar="FILE")
    p_roof.add_argument("--json", action="store_true", dest="as_json", default=argparse.SUPPRESS,
                        help="Emit structured JSON envelope")

    return parser


def _dispatch(args: argparse.Namespace, *, as_json: bool, compact: bool) -> int:
    try:
        backend = get_backend(args.backend)
    except ValueError as exc:
        resp = AgentResponse(command="init", backend="unknown", status="fail", exit_code=EXIT_ERROR, summary=str(exc))
        return _emit(resp, as_json=as_json, compact=compact, human_fn=lambda r: r.summary)

    if args.command == "roofline":
        resp = run_roofline(backend, quick=args.quick, device=args.device, gpu=args.gpu,
                            timeout_s=args.timeout, out_path=args.out)
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_roofline_human)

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
        resp = run_catalog(
            backend,
            scope=args.scope,
            framework=args.framework,
            manifest_dirs=args.manifest_dir,
        )
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_kb_human)

    if args.command == "opt":
        if args.opt_cmd == "status":
            resp = run_opt_status(backend)
        elif args.opt_cmd == "check":
            resp = run_opt_check(backend)
        elif args.opt_cmd == "enable":
            resp = run_opt_enable(
                backend,
                num_hidden_layers=args.layers,
                max_num_seqs=args.max_seqs,
                piecewise=args.piecewise,
                safe_cap=args.safe_cap,
                disable=args.disable,
                verbose=args.verbose,
            )
        else:
            resp = run_opt_graph_budget(
                backend,
                num_hidden_layers=args.layers,
                max_num_seqs=args.max_seqs,
                piecewise=args.piecewise,
                safe_cap=args.safe_cap,
            )
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_opt_human)

    if args.command == "verify-media":
        resp = run_verify_media(
            backend,
            args.paths,
            min_frames=args.min_frames,
            require_yuv420p=not args.allow_non_yuv420p,
        )
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_verify_media_human)

    if args.command == "selftest":
        resp = run_selftest(
            backend,
            suites=args.suite,
            kb_ids=args.kb_ids,
            out_path=args.out,
            diff_path=args.diff,
            fail_on_regression=args.fail_on_regression,
            experimental=args.experimental,
        )
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_selftest_human)

    if args.command == "fix":
        if args.fix_cmd == "show":
            resp = run_fix_show(backend, args.kb_id)
        elif args.fix_cmd == "apply":
            cmd = list(args.cmd)
            if cmd and cmd[0] == "--":
                cmd = cmd[1:]
            resp = run_fix_apply(
                backend,
                args.kb_id,
                cmd,
                patch_target=args.patch_target,
                dry_run=args.dry_run,
                timeout_s=args.timeout,
            )
        else:
            resp = run_fix_verify(backend, args.kb_id, skip_before=args.skip_before)
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_fix_human)

    if args.command == "cap":
        if args.cap_cmd == "search":
            resp = run_cap_search(
                backend,
                query=args.query,
                task=args.task,
                installed_only=args.installed,
                manifest_dirs=args.manifest_dir,
                limit=args.limit,
            )
        elif args.cap_cmd == "show":
            resp = run_cap_show(backend, args.cap_id, manifest_dirs=args.manifest_dir)
        else:
            resp = run_cap_check(backend, args.cap_id, manifest_dirs=args.manifest_dir, with_guard=args.with_guard)
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_cap_human)

    if args.command == "guard":
        if args.guard_cmd == "list":
            resp = run_guard_list(backend, cap_id=args.cap)
        else:
            resp = run_guard(
                backend,
                guard_ids=args.guard_ids,
                cap_id=args.cap,
                degraded=args.degraded,
                timeout_s=args.timeout,
            )
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_guard_human)

    if args.command == "data":
        if args.data_cmd == "status":
            resp = run_data_status(backend)
        else:
            resp = run_data_update(backend, ref=args.ref, source=args.source)
        return _emit(resp, as_json=as_json, compact=compact, human_fn=format_data_human)

    return EXIT_ERROR


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    passthrough: list[str] | None = None
    if "--" in raw_argv:
        idx = raw_argv.index("--")
        passthrough = raw_argv[idx + 1 :]
        raw_argv = raw_argv[:idx]

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if passthrough is not None:
        if args.command == "run":
            args.cmd = passthrough
        elif args.command == "profile":
            args.script = passthrough
        elif args.command == "fix" and getattr(args, "fix_cmd", None) == "apply":
            args.cmd = passthrough
    as_json = bool(getattr(args, "as_json", False))
    compact = bool(getattr(args, "compact", False))
    try:
        return _dispatch(args, as_json=as_json, compact=compact)
    except Exception as exc:
        resp = AgentResponse(
            command=getattr(args, "command", "unknown") or "unknown",
            backend=getattr(args, "backend", "auto") or "auto",
            status="fail",
            exit_code=EXIT_ERROR,
            summary=f"Unhandled {type(exc).__name__}: {exc}",
            facts={
                "exception_type": type(exc).__name__,
                "traceback_tail": truncate_text(traceback.format_exc(), 1600),
            },
        )
        return _emit(resp, as_json=as_json, compact=compact, human_fn=lambda r: f"[cngpu {r.command}] ERROR: {r.summary}")


if __name__ == "__main__":
    raise SystemExit(main())
