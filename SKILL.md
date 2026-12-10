---
name: cngpu-s5000
description: Operate, selftest, fix, profile, debug, and benchmark AI/LLM/robotics workloads on Moore Threads MTT S5000 (mp_31, MUSA 5.2+) using the unified `cngpu` agent-native CLI.
---

# Using `cngpu-kit` on MTT S5000

Always pass `--json` when invoking `cngpu` from an agent. `cngpu` guarantees a structured JSON envelope (`status`, `exit_code`, `summary`, `facts`, `anomalies`, `next_actions`) — even on unhandled runtime exceptions (`main()` catches unexpected errors and emits `status: "fail", exit_code: 1` instead of a raw Python traceback).

## `doctor` Status / Severity / Exit-Code Contract
- Any anomaly with `severity == "error"` → `status == "fail"` and `exit_code == 2` (`EXIT_ENV_FAIL`).
- No `error`, at least one `severity == "warn"` → `status == "warn"` and `exit_code == 0`.
- Only `info` or no anomalies → `status == "ok"` and `exit_code == 0`.
- 0 detected GPUs emits `severity: "warn"` (`status: "warn"`, `exit_code: 0`) by default and `severity: "error"` (`status: "fail"`, `exit_code: 2`) with `--require-gpu`.

## Standard Agent Closed Loop (`doctor → selftest → kb match → fix apply/verify → run → profile → bench-ab`)

1. **Inspect host & capabilities first**:
   ```bash
   cngpu doctor --require-gpu --json
   cngpu catalog --json
   ```

2. **Run executable errata selftest (check which known bugs are alive on this SDK)**:
   ```bash
   cngpu run --gpus 1 --timeout 180 --json -- \
     cngpu selftest --diff baselines/s5000-musa520-2026-12.json --json
   ```
   Verdicts are strictly 4-state: `present` | `absent` | `skipped` | `inconclusive` (`skipped` never implies `absent`).
   **Calibration rule:** `absent` is a positive claim that only a probe with recorded `calibrated_positive` evidence may make; any uncalibrated negative result is automatically downgraded to `inconclusive`.

3. **Match any error against the 21-entry S5000 KB & apply/verify executable fixes**:
   ```bash
   cngpu kb match "CUDA error 700" --json
   cngpu fix show S5000-MCC-006 --json
   cngpu fix verify S5000-MCC-006 --json
   cngpu fix apply S5000-LLM-001 --json -- python3 serve.py
   ```
   For `s5000-infra` runtime optimizations & MUSA Graph budgeting:
   ```bash
   cngpu opt check --json
   cngpu opt graph-budget --layers 48 --max-seqs 256 --json
   eval "$(cngpu opt enable --layers 48)"
   ```

4. **Run GPU workloads safely through `cngpu run` (advisory flock lease + process-group reaper)**:
   ```bash
   cngpu run --gpus 1 --timeout 300 --json -- python3 train.py
   cngpu run --gpus 1 --disable-egl --clean-warp-cache --timeout 300 --json -- python3 smoke.py
   ```

5. **Profile bottlenecks & audit compiled MUSA `.mubin` / `.fatbin` binaries**:
   ```bash
   cngpu profile --top 15 --json -- bench.py
   cngpu inspect-elf /tmp/warp-cache --strict --json
   ```

6. **Verify optimizations (interleaved A/B) and headless renders/videos**:
   ```bash
   cngpu bench-ab --gpu-ids 7 --baseline "python3 run.py --v1" --candidate "python3 run.py --v2" \
     --warmup 1 --iters 5 --metric-regex "fps=([0-9.]+)" --higher-is-better --json
   cngpu verify-media out/demo.mp4 out/hero.png --json
   ```

## Hard Safety Rules on MTT S5000
- **Never** read `/sys/kernel/mm/memory_peers/mt_peermem/*` (kernel NULL-deref hazard if `mt_peermem` loaded before `mtgpu`; `cngpu doctor` & `selftest` check `/proc/modules` safely).
- **Never** pass global `-mtgpu-maxregcnt` to `mcc 5.2`; use `-mllvm -mtgpu-max-attr-reg=8`.
- **Never** mutate vendor Python virtualenvs; use isolated overlay venvs.
- Always confirm `cngpu doctor --quick --json` shows leased GPUs back at `0 MiB` when finished.
