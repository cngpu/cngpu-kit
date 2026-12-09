# AGENTS.md — Operating Guide for AI Agents Using `cngpu-kit`

This repository provides `cngpu`, a zero-dependency agent-native CLI for Chinese domestic GPUs (first-class **Moore Threads MTT S5000 / `mp_31` / MUSA 5.2+**).

## Default Rules
1. Always invoke `cngpu` with `--json` when parsing outputs programmatically.
2. Start every session on an unfamiliar S5000 node with `cngpu doctor --json`.
3. Never run raw GPU workloads directly without GPU isolation when sharing a node — wrap them in `cngpu run --gpus N --timeout T --json -- <cmd>`.
4. Before spending turns guessing any MUSA 5.2 / `mcc` / `vLLM` / `SGLang` / `Warp` / `MCCL` / `Mooncake` error, query `cngpu kb match --query "<error>" --json`.
5. Use `cngpu inspect-elf <dir_or_mubin> --strict --json` whenever debugging `CUDA error 700/716` or slow custom MUSA kernels.
6. Use `cngpu bench-ab` (interleaved trials) for every speedup claim.

See `SKILL.md` for the full command cheat sheet and semantic exit codes (`0=ok`, `1=error`, `2=env/lease fail`, `3=check fail`, `4=ELF ABI hazard`, `124=timeout`).
