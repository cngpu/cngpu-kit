# AGENTS.md — Operating Guide for AI Agents Using `cngpu-kit`

`cngpu` is the single agent-native CLI entrypoint for Chinese domestic GPUs (first-class **Moore Threads MTT S5000 / `mp_31` / MUSA 5.2+**), featuring an executable errata version matrix (`cngpu selftest`), executable remediations (`cngpu fix`), and automatic delegation to `s5000_opt` when `s5000-infra` is installed.

## Default Rules
1. Always invoke `cngpu` with `--json` when parsing outputs programmatically.
2. Start every session on an S5000 node with `cngpu doctor --require-gpu --json` and `cngpu selftest --json` (or `--diff baselines/s5000-musa520-2026-12.json` after SDK upgrades).
3. Use `cngpu fix show|apply|verify <KB_ID>` and `cngpu opt {status,check,enable,graph-budget}` rather than hand-typing scattered env vars or patches.
4. Wrap GPU workloads in `cngpu run --gpus N --timeout T --json -- <cmd>` (advisory `flock` leases prevent multi-agent collisions; process-group reaping prevents zombie VRAM).
5. Query `cngpu kb match "<error>" --json` before guessing any MUSA 5.2 / `mcc` / `vLLM` / `SGLang` / `Warp` / `MCCL` / `Mooncake` failure.
6. Run `cngpu inspect-elf <dir_or_mubin> --strict --json` for `CUDA error 700/716`, `cngpu bench-ab` for speedups, and `cngpu verify-media` for headless renders/videos.

See `SKILL.md` for the full closed loop, 4-state verdict rules, and semantic exit codes (`0/1/2/3/4/124`).
