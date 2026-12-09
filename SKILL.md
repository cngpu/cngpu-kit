---
name: cngpu-s5000
description: Operate, configure, profile, debug, and benchmark AI/LLM/robotics workloads on Moore Threads MTT S5000 (mp_31, MUSA 5.2+) using the unified `cngpu` agent-native CLI.
---

# Using `cngpu-kit` on MTT S5000

Always pass `--json` when invoking `cngpu` from an agent. `cngpu` guarantees a structured JSON envelope (`status`, `exit_code`, `summary`, `facts`, `anomalies`, `next_actions`) — even on unhandled runtime exceptions (`main()` catches unexpected errors and emits `status: "fail", exit_code: 1` instead of a raw Python traceback).

## `doctor` Status / Severity / Exit-Code Contract
- Any anomaly with `severity == "error"` → `status == "fail"` and `exit_code == 2` (`EXIT_ENV_FAIL`).
- No `error`, at least one `severity == "warn"` → `status == "warn"` and `exit_code == 0`.
- Only `info` or no anomalies → `status == "ok"` and `exit_code == 0`.
- Specifically, 0 detected GPUs emits `severity: "warn"` (`status: "warn"`, `exit_code: 0`) by default so CPU dev hosts succeed, and `severity: "error"` (`status: "fail"`, `exit_code: 2`) when `--require-gpu` is passed.

## Standard Agent Loop

1. **Inspect host & capabilities first**:
   ```bash
   cngpu doctor --require-gpu --json
   cngpu catalog --json
   ```
   Check `facts.doctor_provider` (`s5000_opt` when `s5000-infra` is installed, else `builtin`), `facts.gpus.idle_indices`, and `anomalies`.

2. **Check the S5000 Errata KB before debugging any MUSA error**:
   ```bash
   cngpu kb match "CUDA error 700" --json
   cngpu kb match --stderr-file /tmp/fail.log --json
   ```
   Every entry includes `verified_by` (`local-hw` or `upstream-reported`).

3. **Enable & verify `s5000-infra` (`s5000_opt`) runtime patches & MUSA Graph budget**:
   ```bash
   cngpu opt status --json
   cngpu opt check --json
   cngpu opt graph-budget --layers 48 --max-seqs 256 --json
   eval "$(cngpu opt enable --layers 48)"
   ```

4. **Run GPU workloads through `cngpu run` (advisory flock lease + process-group reaper)**:
   ```bash
   cngpu run --gpus 1 --timeout 300 --json -- python3 train.py
   # Headless MuJoCo/Warp robotics with isolated JIT cache:
   cngpu run --gpus 1 --disable-egl --clean-warp-cache --timeout 300 --json -- python3 smoke.py
   ```
   Check `facts.vram_clean_after` (`true` / `false` / `null` if post-run query missed the card) and `facts.rss_slope_mb_per_s`.

5. **Profile bottlenecks without GUI traces**:
   ```bash
   cngpu profile --top 15 --json -- bench.py
   cngpu profile --trace /tmp/trace.json --json
   ```
   Delegates automatically to `s5000_opt.profiler` when installed; captures native FD 1 stdout so `--json` is never corrupted.

6. **Audit compiled `.mubin` / `.fatbin` binaries (`libmtrtc` & `mcc 5.2` offload bundles)**:
   ```bash
   cngpu inspect-elf /tmp/warp-cache --strict --json
   ```
   Exit `4` flags critical `mcc 5.2.0` hazards (`NONINLINED_BOOL_*`, `NONINLINED_TRAILING_PTR_SPILL`, `REG240_SPILL_FAULT`, `TRUNCATED_OFFLOAD_BUNDLE`).

7. **Verify optimizations (interleaved A/B) and headless renders/videos**:
   ```bash
   cngpu bench-ab --gpu-ids 7 --baseline "python3 run.py --v1" --candidate "python3 run.py --v2" \
     --warmup 1 --iters 5 --metric-regex "fps=([0-9.]+)" --higher-is-better --json
   cngpu verify-media out/demo.mp4 out/hero.png --json
   ```

## Hard Safety Rules on MTT S5000
- **Never** read `/sys/kernel/mm/memory_peers/mt_peermem/*` (kernel NULL-deref hazard if `mt_peermem` loaded before `mtgpu`; `cngpu doctor` uses `/proc/modules` safely).
- **Never** pass global `-mtgpu-maxregcnt` to `mcc 5.2`; use `-mllvm -mtgpu-max-attr-reg=8`.
- **Never** mutate vendor Python virtualenvs; use isolated overlay venvs.
- Always confirm `cngpu doctor --quick --json` shows leased GPUs back at `0 MiB` when finished.
