---
name: cngpu-s5000
description: Operate, profile, debug, and benchmark AI/LLM/robotics workloads on Moore Threads MTT S5000 (mp_31, MUSA 5.2+) using the `cngpu` agent-native CLI.
---

# Using `cngpu-kit` on MTT S5000

Always pass `--json` when invoking `cngpu` from an agent so you receive a bounded, structured envelope (`status`, `exit_code`, `summary`, `facts`, `anomalies`, `next_actions`).

## Standard Agent Loop

1. **Inspect the host first (never guess hardware or free GPUs)**:
   ```bash
   cngpu doctor --json
   ```
   Check `facts.gpus.idle_indices`, `facts.musa`, `facts.hardware_invariants`, and `anomalies`.

2. **Check the community Errata KB before debugging any MUSA error**:
   ```bash
   cngpu kb match --query "CUDA error 700" --json
   cngpu kb match --stderr-file /tmp/fail.log --json
   cngpu catalog --json
   ```
   All 21 built-in entries are hardware-verified across 6 S5000 repos (`s5000-infra`, `s5000-sim-lab`, `cycles_musa`, `commx_musa`, `deepinfer_musa`, `specserve_musa`).

3. **Run every GPU job through `cngpu run` (prevents GPU collisions, hangs, and zombie VRAM)**:
   ```bash
   cngpu run --gpus 1 --timeout 300 --json -- python3 train.py
   # For headless MuJoCo/Warp robotics with clean JIT cache:
   cngpu run --gpus 1 --disable-egl --clean-warp-cache --timeout 300 --json -- python3 smoke.py
   ```
   Check `facts.vram_clean_after` and `facts.rss_slope_mb_per_s` (sustained host RSS growth on Warp MUSA -> set `wp.config.enable_mempools_at_init = False`).

4. **Profile bottlenecks without reading giant GUI traces**:
   ```bash
   cngpu profile --top 15 --json -- bench.py
   # Or summarize an existing Chrome/PyTorch trace:
   cngpu profile --trace /tmp/trace.json --json
   ```

5. **Audit compiled MUSA `.mubin` / `.fatbin` binaries for `mp_31` compiler/ABI hazards**:
   ```bash
   cngpu inspect-elf /tmp/warp-cache --strict --json
   ```
   Exit code `4` indicates critical `mcc 5.2.0` hazards (`NONINLINED_BOOL_*`, `NONINLINED_TRAILING_PTR_SPILL`, `REG240_SPILL_FAULT`).

6. **Verify optimizations with warm-cache interleaved A/B benchmarks**:
   ```bash
   cngpu bench-ab --baseline "python3 run.py --v1" --candidate "python3 run.py --v2" \
     --warmup 1 --iters 5 --metric-regex "fps=([0-9.]+)" --higher-is-better --json
   ```

## Hard Safety Rules on MTT S5000
- **Never** read `/sys/kernel/mm/memory_peers/mt_peermem/*` (use `cngpu doctor`, which checks `/proc/modules` safely).
- **Never** pass global `-mtgpu-maxregcnt` to `mcc 5.2` (miscompiles on `mp_31`); use `-mllvm -mtgpu-max-attr-reg=8`.
- **Never** mutate vendor Python virtualenvs; use isolated overlay venvs.
- Always check `cngpu doctor --quick --json` after finishing to verify leased GPUs returned to `0 MiB`.
