# AGENTS.md — Operating Guide for AI Agents Using `cngpu-kit`

`cngpu` is the single agent-native CLI entrypoint for Chinese domestic GPUs (first-class **Moore Threads MTT S5000 / `mp_31` / MUSA 5.2+**). When domain repos like `s5000-infra` (`s5000_opt`) are installed, `cngpu` delegates directly to them instead of maintaining duplicate logic.

## Default Rules
1. Always invoke `cngpu` with `--json` when parsing outputs programmatically.
2. Start every session with `cngpu doctor --require-gpu --json` and `cngpu catalog --json`.
3. Use `cngpu opt {status,check,enable,graph-budget}` to activate and verify `S5000_OPT_ENABLE=1` and rotation-free MUSA Graph budgets (`<= 1,750`).
4. Wrap GPU workloads in `cngpu run --gpus N --timeout T --json -- <cmd>` (advisory `flock` leases prevent multi-agent collisions; process-group reaping prevents zombie VRAM).
5. Query `cngpu kb match "<error>" --json` before guessing any MUSA 5.2 / `mcc` / `vLLM` / `SGLang` / `Warp` / `MCCL` / `Mooncake` failure.
6. Run `cngpu inspect-elf <dir_or_mubin> --strict --json` for `CUDA error 700/716` or custom MUSA kernel debugging, `cngpu bench-ab` for speedups, and `cngpu verify-media` for headless renders/videos.

See `SKILL.md` for the full command loop, `doctor` severity/status contract, and semantic exit codes (`0/1/2/3/4/124`).
