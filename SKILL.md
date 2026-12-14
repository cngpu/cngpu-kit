---
name: cngpu
description: Unified agent-native GPU infra CLI (`cngpu`) — discover reusable kernels/wheels (`cap`), run executable errata selftests (`selftest`), apply fixes (`fix`), lease GPUs (`run`), profile, and audit ELF binaries across Chinese domestic GPUs (`mtt-s5000`, `thead-zhenwu-810e` / `ppu`, `mtt-s4000`, `dcu-z100`, `ascend-910a` / `910a`).
---

# Using `cngpu-kit` (Quick Intent Routing)

Always pass `--json` when invoking `cngpu` from an agent. Every command returns a bounded JSON envelope (`status`, `exit_code`, `summary`, `facts`, `anomalies`, `next_actions`) — even on unhandled exceptions (`main()` catches errors and emits `status: "fail", exit_code: 1`).

By default `cngpu` auto-detects the card (`--card auto`). Override explicitly when querying offline or targeting a specific pack:
`--card mtt-s5000` (`s5000`) · `--card thead-zhenwu-810e` (`ppu` / `810e`) · `--card mtt-s4000` (`s4000`) · `--card dcu-z100` (`dcu` / `z100`) · `--card ascend-910a` (`910a` / `ascend` / `npu`).

| What you want to do | Commands |
|---|---|
| **1. Inspect the machine & SDK health** | `cngpu doctor --require-gpu --json` → `cngpu selftest --json` |
| **2. Find reusable kernels / wheels (don't reinvent)** | `cngpu cap search "<task>" --json` → `cngpu cap show <id> --json` → `cngpu cap check <id> --with-guard --json` |
| **3. Hit an error / hang / NaN** | `cngpu kb match "<error>" --json` → `cngpu fix show/apply/verify <ID> --json` |
| **4. Gate performance & run GPU jobs safely** | `cngpu guard run --json` · `cngpu run --gpus 1` · `cngpu profile` · `cngpu inspect-elf --strict` · `cngpu bench-ab` |
| **5. Measure an idle GPU or NPU** | `cngpu roofline --quick --gpu 0 --out roofline.json --json` |

For a full sweep, omit `--quick`. Auto-detection tries `musa`, `npu`, `mlu`, then `cuda`. Override with `--device`. Check `facts.compute` and `facts.launch_overhead` for unsupported operations before using `facts.analysis.hardware_invariants_draft`. Null metrics are unmeasured. Exit 2 means PyTorch or the requested device is unavailable.

## Hard Contracts

- **`doctor` consistency**: any `severity == "error"` → `status == "fail"` & `exit_code == 2`; no `error` with any `warn` → `status == "warn"` & `exit_code == 0`; else `status == "ok"` & `exit_code == 0`. (0 GPUs is `warn` by default, `error/fail/2` with `--require-gpu`.)
- **`selftest` & `guard` 4-state calibration rule**: `selftest` verdicts are `present` | `absent` | `skipped` | `inconclusive`; `guard` verdicts are `pass` | `fail` | `skipped` | `inconclusive`. **`absent` and `pass` are positive claims that only calibrated checks (`calibrated_positive` / `calibrated_regression`) may make; any uncalibrated result automatically downgrades to `inconclusive`.**

## Standard Agent Loop on MTT S5000 (`mtt-s5000` Card Pack)

1. **Inspect host & check which known errata are alive**:
   ```bash
   cngpu doctor --require-gpu --json
   cngpu run --gpus 1 --timeout 180 --json -- \
     cngpu selftest --diff baselines/s5000-musa520-2026-12.json --json
   ```

2. **Before writing custom kernels or tooling, search ready-made S5000 wheels**:
   ```bash
   cngpu cap search "batch camera" --json
   cngpu cap search --task gemm --json
   cngpu cap show s5000-fp8-gemm --json
   cngpu cap check s5000-opt-runtime --json
   ```
   Covers all 9 `s5000-infra/kernels/` packages, `s5000_opt`, `s5000-sim-lab` (Warp wheel, 118,896 FPS `MusaBatchCamera`, MCCL RL, Replicator PBR, Viser), and community repos (`cycles_musa`, `commx_musa`, `deepinfer_musa`, `specserve_musa`).

3. **Match errors & apply/verify executable fixes**:
   ```bash
   cngpu kb match "CUDA error 700" --json
   cngpu fix show S5000-MCC-006 --json
   cngpu fix verify S5000-MCC-006 --json
   cngpu fix apply S5000-LLM-001 --json -- python3 serve.py
   ```
   For `s5000-infra` runtime hooks & MUSA Graph budgeting:
   ```bash
   cngpu opt check --json
   cngpu opt graph-budget --layers 48 --max-seqs 256 --json
   eval "$(cngpu opt enable --layers 48)"
   ```

4. **Run GPU workloads safely (`flock` lease + process-group reaper), profile, audit, benchmark**:
   ```bash
   cngpu run --gpus 1 --timeout 300 --json -- python3 train.py
   cngpu profile --top 15 --json -- bench.py
   cngpu inspect-elf /tmp/warp-cache --strict --json
   cngpu bench-ab --gpu-ids 7 --baseline "python3 v1.py" --candidate "python3 v2.py" --json
   cngpu verify-media out/demo.mp4 out/hero.png --json
   ```

## Hard Safety Rules on MTT S5000
- **Never** read `/sys/kernel/mm/memory_peers/mt_peermem/*` (kernel NULL-deref hazard if `mt_peermem` loaded before `mtgpu`; `cngpu doctor` & `selftest` check `/proc/modules` safely).
- **Never** pass global `-mtgpu-maxregcnt` to `mcc 5.2`; use `-mllvm -mtgpu-max-attr-reg=8`.
- **Never** mutate vendor Python virtualenvs; use isolated overlay venvs.
- Always confirm `cngpu doctor --quick --json` shows leased GPUs back at `0 MiB` when finished.
