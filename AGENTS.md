# AGENTS.md — Operating Guide for AI Agents Using `cngpu-kit`

`cngpu` is the unified agent-native CLI across Chinese domestic GPUs, with **Moore Threads MTT S5000 (`mtt-s5000`)** as its first complete card pack.

## Default Rules
1. Always pass `--json` when parsing outputs programmatically.
2. Start a session with `cngpu doctor --require-gpu --json` and `cngpu selftest --json`.
3. **Before writing custom kernels or infra from scratch**, search ready-made card wheels with `cngpu cap search "<task>" --json` → `cngpu cap show <id> --json` → `cngpu cap check <id> --json`.
4. Before debugging any MUSA error/hang/NaN, run `cngpu kb match "<error>" --json` and `cngpu fix show|apply|verify <KB_ID> --json`.
5. Wrap GPU jobs in `cngpu run --gpus N --timeout T --json -- <cmd>` (advisory `flock` leases + full process-group reaping).
6. Use `cngpu profile`, `cngpu inspect-elf --strict`, `cngpu bench-ab`, and `cngpu verify-media` for profiling, ABI checks, A/B speedups, and headless media validation.

See `SKILL.md` for the quick routing table, calibration rule, and semantic exit codes (`0/1/2/3/4/124`).
