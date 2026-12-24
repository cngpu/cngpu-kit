# `cngpu` (`cngpu-kit`) — Unified Agent-Native Infra CLI for Chinese Domestic GPUs

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

> **琥珀核（Amber Core · [cngpu.org](https://cngpu.org)）** 国产算力卡开源社区官方命令行工具。零第三方依赖，纯 Python（3.10+），内置离线数据快照，用于查询国产算力卡真机验证过的开源库、运行校准勘误体检与性能基线回归检查。

**`cngpu-kit`** (PyPI package: `cngpu`, CLI: `cngpu`) is a zero-dependency pure-Python CLI + agent playbook ([`SKILL.md`](https://github.com/cngpu/cngpu-kit/blob/main/SKILL.md) / [`AGENTS.md`](https://github.com/cngpu/cngpu-kit/blob/main/AGENTS.md)) built as a **common control plane across Chinese domestic GPUs**, shipping **5 per-card packs** out of the box (`mtt-s5000`, `thead-zhenwu-810e`, `mtt-s4000`, `dcu-z100`, `ascend-910a`).

It answers the three core questions an AI coding agent faces on a domestic GPU server:
1. **"What ready-made wheels/kernels already exist for my task on this card?"** → **`cngpu cap`** (live availability check, install command, minimal code snippet, and verify command across built-in packs + live `cngpu.yaml` manifests)
2. **"Which known SDK/compiler/driver bugs are alive here, and how do I fix them?"** → **`cngpu selftest`** (4-state calibrated executable version matrix + `--diff` across SDK upgrades) + **`cngpu fix`** (executable env vars, build flags, and git patches)
3. **"Did my install/change actually hit the verified performance & accuracy baseline?"** → **`cngpu guard`** & **`cngpu cap check --with-guard`** (calibrated 4-state regression gate; uncalibrated passes downgrade to `inconclusive`)

---

## Supported Card Packs (`--card <id>` or Auto-Detect)

| Card Pack (`--card`) | Aliases | Capabilities (`cap`) | Errata (`kb` / `fix`) | Executable `selftest` Probes | Backend Delegation |
|---|---|---:|---:|---|---|
| **`mtt-s5000`** *(Moore Threads MTT S5000, `mp_31`)* | `s5000`, `musa_s5000` | **19** (`s5000-infra`, `s5000-sim-lab`, 4 community repos) | **21** | **10** (9 live-calibrated on MUSA 5.2.0 + 4 `--experimental`) | `s5000_opt.{doctor,profiler}` |
| **`thead-zhenwu-810e`** *(Alibaba T-Head Zhenwu 810E PPU, `ppu_10`)* | `ppu`, `810e`, `zw810e` | **10** (`zw810e-infra` 7 tracks + `vllm-sail` / `sglang-for-sail`) | **10** | **6** (`ppu_probes.py`: **4 live-calibrated on PPU_SDK 2.0.0**, 2 honest `inconclusive`, archived baseline) | `ppu_opt.doctor` |
| **`mtt-s4000`** *(Moore Threads MTT S4000, `mp_22`)* | `s4000`, `musa_s4000` | **4** (`lx6800/s4000-infra`) | **10** | `none` (lightweight KB + executable `apply` env/flags) | `mthreads-gmi` |
| **`dcu-z100`** *(Hygon DCU Z100/Z100L, `gfx906`)* | `z100`, `dcu`, `hygon` | **3** (`sibadaaa/z100-vllm`) | **7** | `none` (lightweight KB + DTK 26.04 & 6 production env guards) | `hy-smi` / `rocm-smi` |
| **`ascend-910a`** *(Huawei Ascend 910A, `CANN 9.1 / Atlas A1`)* | `910a`, `ascend`, `npu` | **3** (`sentcat7/qwen-image-ascend`, `sentcat7/minimax-h3-ascend` incl. TIK FlashAttention K1; WIP) | **6** | `none` (upstream-reported KB + `ACL_OP_COMPILER_CACHE_DIR` / RoPE patch apply) | `npu-smi` |

---

## Architecture: Common Core + Per-Card Packs

K500SM_AI (gfx928) also supports live hardware discovery with `cngpu --card dcu-k500sm-ai doctor --require-gpu --json` or `--card auto`. The generic Hygon aliases select the detected card series. When hy-smi cannot identify a supported series, auto-detection fails with instructions to verify the model and select an explicit card. Missing utilization is reported as null while valid VRAM and device identity are retained. Use `cngpu data update` to refresh its catalog from cngpu-data.

> **Single Source of Truth**: All card metadata, errata, capabilities, performance guards, and live-silicon baselines are maintained in **[`cngpu/cngpu-data`](https://github.com/cngpu/cngpu-data)**. `cngpu-kit` bundles an offline snapshot (`cngpu_kit/data_snapshot/`) for air-gapped GPU servers — **do not edit `cngpu_kit/data_snapshot/` directly; submit all data PRs to `cngpu/cngpu-data`** and pull updates with `cngpu data update`.

```text
cngpu_kit/
├── cli.py, schema.py, manifests.py     # Common core: --json envelope, exit codes, cngpu.yaml discovery
├── data_store.py                       # Resolves $CNGPU_DATA_DIR -> ~/.cache/cngpu-kit/data -> data_snapshot/
├── commands/                           # cap, kb, selftest, fix, guard, roofline, data, doctor, run, profile, inspect-elf, bench-ab, verify-media, opt, catalog
├── backends/                           # Auto-detected or --card selected hardware backends
│   ├── base.py                         # Pluggable HardwareBackend interface
│   ├── musa_s5000.py                   # Moore Threads MTT S5000 (mp_31) — delegates to s5000_opt
│   ├── ppu_810e.py                     # Alibaba T-Head Zhenwu 810E (ppu_10) — delegates to ppu_opt
│   ├── musa_s4000.py                   # Moore Threads MTT S4000 (mp_22)
│   ├── hygon_dcu.py                    # Hygon DCU Z100/Z100L (gfx906 / DTK 26.04)
│   └── ascend_910a.py                  # Huawei Ascend 910A (CANN / Atlas A1, npu-smi)
├── data_snapshot/                      # GENERATED offline snapshot synced from cngpu/cngpu-data (DO NOT EDIT HERE)
└── probes/                             # Executable static & micro probes (`static`, `mcc`, `runtime`, `ppu_probes`)
```

Adding support for another domestic GPU (e.g., Ascend 910B/910C) only requires adding `backends/<card>.py`, `data/<card>/{capabilities,errata,catalog}.json`, and optional `probes/` — the CLI contract, `cngpu.yaml` plugin protocol, and `SKILL.md` loop stay identical.

---

## Quick Start (Python >= 3.10, Zero Runtime Dependencies)

```bash
pip install cngpu
cngpu --version

# Or install from source:
# git clone https://github.com/cngpu/cngpu-kit.git && cd cngpu-kit && pip install -e . --no-build-isolation

# 1. Discover ready-made kernels & wheels for your card (auto-detected or pass --card):
cngpu cap search "batch camera" --json
cngpu --card ppu cap search "int8" --json
cngpu --card s4000 kb match "block-size 16" --json
cngpu --card dcu kb list --json
cngpu --card 910a cap search "qwen" --json
cngpu --card 910a kb match "561000" --json

# 2. Check/update synced cngpu-data snapshot & run executable errata selftest:
cngpu data status --json
cngpu data update --json
cngpu --card s5000 selftest --json
cngpu --card ppu selftest --json

# 3. Measure an idle accelerator in the current PyTorch environment:
cngpu roofline --quick --gpu 0 --out roofline.json --json
```

`roofline` runs PyTorch in a separate process. Auto-detection tries MUSA, Ascend NPU, Cambricon MLU, then CUDA (including Zhenwu PPU, Hygon DCU, MetaX, Iluvatar and NVIDIA). Use `--device` to select the PyTorch backend independently of the card pack. Omit `--quick` for the full sweep.

The snapshot contains the full response. Inspect `facts.device`, `facts.environment` and `facts.analysis.hardware_invariants_draft` alongside the raw samples. HBM uses the median bandwidth at tensor sizes of at least 256 MiB, falling back to the largest tested size. The inferred L2 cliff uses combined read and write bytes. Unsupported operations include a reason and leave their derived metrics null. Missing PyTorch or an unavailable device returns exit code 2.

---

## `mtt-s5000` Card Pack: Reusable Capabilities (`cngpu cap`)

`cngpu cap` dynamically aggregates `provides:` entries from local/installed [`cngpu.yaml`](https://github.com/cngpu/cngpu-kit/blob/main/docs/cngpu-manifest-spec.md) manifests on top of `data/mtt_s5000/capabilities.json`, probing live local availability (`available`, `python_importable`, `local_path`):

- **`cngpu/s5000-infra` (9 kernel packages + `s5000_opt`)**: `s5000-bf16-gemm`, `s5000-fp8-gemm`, `s5000-fa256-bwd`, `s5000-bsa-mp31`, `s5000-moe-fusion`, `s5000-kvcacheio`, `s5000-vmm-sleep`, `s5000-sglang-hicache`, `s5000-train-ops`, `s5000-opt-runtime`
- **`cngpu/s5000-sim-lab` (5 robotics/vision stacks)**: `s5000-warp-wheel`, `s5000-batch-camera` (118,896 FPS native `mp_31` SMEM-BVH2 + LiDAR), `s5000-dist-rl` (8-GPU MCCL), `s5000-pbr-replicator`, `s5000-viser-3d`
- **Community S5000 repos (4 stacks)**: `s5000-cycles-pbr` (`Hsch22/cycles_musa`), `s5000-commx` (`Hsch22/commx_musa`), `s5000-deepinfer-mxfp4` (`Hsch22/deepinfer_musa`), `s5000-specserve` (`Hsch22/specserve_musa`)

When `s5000-infra` (`s5000_opt`) is installed in the same Python environment, `cngpu doctor`, `cngpu profile`, and `cngpu opt` delegate directly to `s5000_opt` as the single source of truth (falling back cleanly to built-in stdlib implementations when absent).

---

## Live Errata Baseline on MTT S5000 (`MUSA 5.2.0-server`, Dec 2026)

Archived snapshot in `cngpu/cngpu-data`: [`baselines/mtt-s5000/musa520-2026-12-spyzss.json`](https://github.com/cngpu/cngpu-data/blob/main/baselines/mtt-s5000/musa520-2026-12-spyzss.json) (**14.6 s**, `9 present / 0 absent / 10 skipped / 2 inconclusive`, 0 MiB leftover VRAM; `S5000-SIM-001` stitched from the `warp-lang==1.21.0.dev0+musa52.mp31` robotics venv as noted in `environment.probe_envs`).

**Strict calibration invariant**: `skipped` is never folded into `absent`, and only probes with recorded `calibrated_positive` evidence may emit `absent` — uncalibrated negatives are automatically downgraded to `inconclusive`.

| KB ID | Suite | Live Verdict (MUSA 5.2.0) | Runtime | `cngpu fix verify` |
|---|---|---|---:|---|
| `S5000-ABI-001` | `static` | **`present`** (`deep_ep` / `mooncake.engine` link `libmusart.so.4`) | 4.05 s | `patches/0003`, `patches/0005` |
| `S5000-LLM-001` | `static` | **`present`** (`vllm_musa` missing auto MUSA graph-cap guard) | 6 ms | **`present → absent`** (`S5000_OPT_ENABLE=1`) |
| `S5000-LLM-002` | `static` | **`present`** (`musa_allreduce_rms_fusion.py` omits `meta['val']`) | 11 ms | **`present → absent`** (`S5000_OPT_ENABLE=1`) |
| `S5000-LLM-004` | `runtime` | **`present`** (`muIpcGetMemHandle` base+1MiB reopened at base+0) | 369 ms | `patches/0005` (`muMemGetAddressRange_v2`) |
| `S5000-LLM-005` | `runtime` | **`present`** (`muMemCreate` recycled page dirty: `1021/1024` non-zero) | 221 ms | `S5000_OPT_ENABLE=1` (`zero_async`) |
| `S5000-MCC-002` | `mcc` | **`present`** (non-inlined trailing 64-bit pointer ABI fault) | 8.82 s | **`present → absent`** (`rc=0, out=135`) |
| `S5000-MCC-006` | `mcc` | **`present`** (LLVM 14 SimplifyCFG hoisted `__activemask()`: `0xffffffff`) | 834 ms | **`present → absent`** (`0x0000ffff / 0xffff0000`) |
| `S5000-TEX-001` | `static` | **`present`** (`MAXIMUM_TEXTURE2D_LINEAR_PITCH = 65408 < 65536`) | 30 ms | Promote to `MU_RESOURCE_TYPE_ARRAY` |
| `S5000-SIM-003` | `static` | **`present`** (MUSA 5.2.0-server missing EGL/Vulkan GPU ICD) | 19 ms | **`present → absent`** (`MUJOCO_GL=disable`) |
| `S5000-COMM-002` | `static` | `inconclusive` (`mt_peermem` loaded; container `dmesg` lacks boot ts; uncalibrated) | 2 ms | Safe `/proc/modules` check |
| `S5000-SIM-001` | `runtime` | `inconclusive` (synthetic fixed/varied-size Warp loops stayed `+0.0 MiB`; moved to `--experimental`) | 560 ms | `WARP_MUSA_DISABLE_MEMPOOL=1` |
| 10 entries | `none` | `skipped` (multi-node, full-model, or uncalibrated repros — 4 retry candidates via `--experimental`, excluded from main counts; see [QUESTIONS.md](https://github.com/cngpu/cngpu-kit/blob/main/QUESTIONS.md)) | 0 ms | `cngpu fix show <ID>` still works |

---

## Live Errata Baseline on Zhenwu 810E PPU (`PPU_SDK 2.0.0-715aa1`, Dec 2026)

Archived snapshot in `cngpu/cngpu-data`: [`baselines/thead-zhenwu-810e/ppusdk200-2026-12-spyzss.json`](https://github.com/cngpu/cngpu-data/blob/main/baselines/thead-zhenwu-810e/ppusdk200-2026-12-spyzss.json) (**6.9 s**, `3 present / 1 absent / 4 skipped / 2 inconclusive`, live idle `PPU-ZW810E` `Driver 2.1.0-ra1f23041713` / `HGGC 13.0` / `torch 2.6.0`, auto-detected by `cngpu --card auto`).

| KB ID | Suite | Live Verdict (`PPU_SDK 2.0.0`) | Runtime | Notes / Calibration |
|---|---|---|---:|---|
| `PPU-ENV-001` | `static` | **`absent`** *(with `envsetup.sh`)* | 0.1 ms | Positively calibrated: `present` in default unsourced shell → `absent` after `source /usr/local/PPU_SDK/envsetup.sh` |
| `PPU-HGCC-001` | `static` | **`present`** (`hgcc --help` defaults to `ppu0015`) | 7.7 ms | Live-calibrated (`810E` requires `--offload-arch=ppu001`) |
| `PPU-MEM-001` | `runtime` | **`present`** (`cudaMemGetInfo` `free - total = +19.29 MiB`) | 2.15 s | Live-calibrated (`103099445232 > 103079215104`) |
| `PPU-DET-001` | `runtime` | **`present`** (`BF16 linear BS=1 vs BS=32 max_abs_diff = 0.062500`) | 4.73 s | Live-calibrated; fixed to `0.0` via `ppu_opt.batch_invariant_mode()` |
| `PPU-VMM-001` | `static` | `inconclusive` (`expandable_segments:True` unset; uncalibrated) | 0.1 ms | Calibration gate protects against uncalibrated negative |
| `PPU-FS-001` | `static` | `inconclusive` (no CPFS/NFS cache vars set; uncalibrated) | 0.1 ms | Calibration gate protects against uncalibrated negative |
| 4 entries | `none` | `skipped` (`PPU-RDMA-001`, `PPU-BAREX-001`, `PPU-FP8-001`, `PPU-ROPE-001`) | 0 ms | `cngpu --card ppu fix show PPU-RDMA-001` resolves local Mooncake patches |

---

## Calibrated Performance Regression Gate (`cngpu guard` & `cap check --with-guard`)

Same calibration invariant as `selftest`: a guard may only emit `pass` if `calibrated_regression` proves it returns `fail` (`exit_code=3`) on a known degraded configuration; uncalibrated passes downgrade to `inconclusive`.

```bash
cngpu guard list --json
cngpu run --gpus 1 --timeout 120 --json -- cngpu guard run --json
cngpu run --gpus 1 --timeout 120 --json -- cngpu cap check s5000-moe-fusion --with-guard --json
```

| Guard ID | Linked Capability | Baseline (`results/*.json`) | Floor | Live Good (MTT S5000) | Live Degraded Calibration (`--degraded` → `FAIL`) |
|---|---|---:|---:|---|---|
| `s5000-guard-hbm-bw` | `s5000-opt-runtime` | `1,327.5 GB/s` | `1,000 GB/s` | **`1,312.8 GB/s`** (`exact_copy=True`) | Host-bounce copy: **`5.63 GB/s`** (`233×` drop → `fail`) |
| `s5000-guard-bf16-gemm` | `s5000-bf16-gemm` | `379.4 TFLOPS` | `260 TFLOPS` | **`365.5 TFLOPS`** (`max_err=1.2e-4`) | FP32 non-TC matmul: **`23.64 TFLOPS`** (`15.5×` drop → `fail`) |
| `s5000-guard-moe-fusion` | `s5000-moe-fusion` | `1,007.8 GB/s` | `600 GB/s` | **`931.0 GB/s`** (`45.3 us, cos=0.99973`) | Eager PyTorch quant: **`96.91 GB/s`** (`9.6×` drop → `fail`) |
| `s5000-guard-batch-camera` | `s5000-batch-camera` | `786,502 FPS` | `300,000 FPS` | **`893,771 FPS`** (`native_mp31, rgb_std=0.14`) | `MUSA_VISION_BACKEND=warp`: **`61,272 FPS`** (`14.6×` drop → `fail`) |

---

## Commands (All Support `--json` and Human-Readable Output)

| Command | Purpose |
|---|---|
| **`cngpu cap {search,show,check} [--with-guard] --json`** | Find reusable per-card kernels/wheels by task, check live local availability, and optionally gate against calibrated performance baselines. |
| **`cngpu roofline [--quick] [--device auto] [--gpu 0] [--timeout 180] [--out FILE] --json`** | Measure HBM/L2 bandwidth, GEMM throughput, eager and graph launch latency, and pinned and pageable host transfers. |
| **`cngpu guard {list,run} [--id ...] [--cap ...] [--degraded] --json`** | Run calibrated 4-state (`pass`/`fail`/`skipped`/`inconclusive`) performance & accuracy regression guards backed by `results/*.json`. |
| **`cngpu data {status,update} [--ref REF] --json`** | Show active `cngpu/cngpu-data` snapshot version/commit or pull the latest data into `~/.cache/cngpu-kit/data`. |
| **`cngpu selftest [--suite ...] [--experimental] [--out f] [--diff base.json] --json`** | Run executable errata probes, emit a 4-state SDK version matrix, and diff across driver/MUSA upgrades. |
| **`cngpu fix {show,apply,verify} <ID> [--patch-target DIR] [-- cmd...] --json`** | Show or apply executable `env` / `build_flags` / git patches, and verify `present → absent`. |
| **`cngpu doctor [--quick] [--require-gpu] --json`** | Delegates to `s5000_opt.doctor` when installed (builtin stdlib fallback). Consistent severity/status/exit-code contract. |
| **`cngpu opt {status,check,enable,graph-budget} --json`** | Inspect/verify `s5000_opt` bootstrap hooks and plan rotation-free MUSA Graph budgets (`<= 1,750`). |
| **`cngpu run --gpus N --timeout T --json -- <cmd>`** | Advisory `flock` GPU lease (`chmod 0o777` on newly created dir; coordinates cooperating `cngpu` agents, not raw `python` processes), full process-group reaper (`SIGTERM → 5s → SIGKILL`), RSS/VRAM monitoring, post-exit VRAM reclamation check. |
| **`cngpu profile [--trace f.json \| -- script.py] --json`** | Delegates to `s5000_opt.profiler` when installed; isolates FD 1 stdout; flags S5000 bottlenecks with KB IDs. |
| **`cngpu inspect-elf <paths...> [--strict] --json`** | Pure-stdlib MTGPU ELF `.note` MessagePack + `mcc 5.2` `__CLANG_OFFLOAD_BUNDLE__` + `llvm-nm` ABI/spill auditor. |
| **`cngpu bench-ab --baseline A --candidate B [--gpu-ids ...] --json`** | Warm-cache interleaved (`A,B,B,A`) A/B benchmarking with `flock` leases and median/P95/stdev/speedup. |
| **`cngpu verify-media <files...> --json`** | Programmatic quality gate for headless PNG/MP4/GIF renders & rollout videos. |
| **`cngpu kb {list,show,match} --json`** | Offline search over 21 S5000 errata (`verified_by: local-hw \| upstream-reported`). |
| **`cngpu catalog [--manifest-dir DIR] --json`** | Dynamic aggregation of `cngpu.yaml` manifests + built-in per-card repo catalog. |

## Semantic Exit Codes

| Code | Meaning |
|---:|---|
| `0` | Success (`status: "ok"` or non-blocking `status: "warn"`) |
| `1` | Generic execution, media validation, argument, or unhandled runtime error (always JSON with `--json`) |
| `2` | Hardware, environment, `opt check`, `cap check`, or GPU lease gate failed |
| `3` | Verification or regression check failed (`fix verify` still `present`, `selftest --diff --fail-on-regression`) |
| `4` | Critical ELF ABI / register-spill / truncated-bundle hazard (`inspect-elf --strict`) |
| `124` | Timeout triggered and full process group reaped (`run` / `bench-ab` / `fix apply`) |

## License

MITNC-1.0 (`LicenseRef-MITNC-1.0`) — see [LICENSE](https://github.com/cngpu/cngpu-kit/blob/main/LICENSE).
