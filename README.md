# `cngpu-kit` — Unified Agent-Native Infra CLI for Chinese Domestic GPUs

**`cngpu-kit`** is a zero-dependency pure-Python CLI (`cngpu`) + agent playbook (`SKILL.md` / `AGENTS.md`) built as a **common control plane across Chinese domestic GPUs**, shipping **4 per-card packs** out of the box (`mtt-s5000`, `thead-zhenwu-810e`, `mtt-s4000`, `dcu-z100`).

It answers the two core questions an AI coding agent faces on a domestic GPU server:
1. **"What ready-made wheels/kernels already exist for my task on this card?"** → **`cngpu cap`** (live availability check, install command, minimal code snippet, and verify command across built-in packs + live `cngpu.yaml` manifests)
2. **"Which known SDK/compiler/driver bugs are alive here, and how do I fix them?"** → **`cngpu selftest`** (4-state calibrated executable version matrix + `--diff` across SDK upgrades) + **`cngpu fix`** (executable env vars, build flags, and git patches)

---

## Supported Card Packs (`--card <id>` or Auto-Detect)

| Card Pack (`--card`) | Aliases | Capabilities (`cap`) | Errata (`kb` / `fix`) | Executable `selftest` Probes | Backend Delegation |
|---|---|---:|---:|---|---|
| **`mtt-s5000`** *(Moore Threads MTT S5000, `mp_31`)* | `s5000`, `musa_s5000` | **19** (`s5000-infra`, `s5000-sim-lab`, 4 community repos) | **21** | **10** (9 live-calibrated on MUSA 5.2.0 + 4 `--experimental`) | `s5000_opt.{doctor,profiler}` |
| **`thead-zhenwu-810e`** *(Alibaba T-Head Zhenwu 810E PPU, `ppu_10`)* | `ppu`, `810e`, `zw810e` | **10** (`zw810e-infra` 7 tracks + `vllm-sail` / `sglang-for-sail`) | **10** | **6** (`ppu_probes.py`: envsetup, hgcc, VMM/alloc, CPFS, meminfo, batch drift — pending live calibration so negatives emit `inconclusive`) | `ppu_opt.doctor` |
| **`mtt-s4000`** *(Moore Threads MTT S4000, `mp_22`)* | `s4000`, `musa_s4000` | **4** (`lx6800/s4000-infra`) | **10** | `none` (lightweight KB + executable `apply` env/flags) | `mthreads-gmi` |
| **`dcu-z100`** *(Hygon DCU Z100/Z100L, `gfx906`)* | `z100`, `dcu`, `hygon` | **3** (`sibadaaa/z100-vllm`) | **7** | `none` (lightweight KB + DTK 26.04 & 6 production env guards) | `hy-smi` / `rocm-smi` |

---

## Architecture: Common Core + Per-Card Packs

```text
cngpu_kit/
├── cli.py, schema.py, manifests.py     # Common core: --json envelope, exit codes, cngpu.yaml discovery
├── commands/                           # Common commands: cap, kb, selftest, fix, doctor, run, profile, inspect-elf, bench-ab, verify-media, opt, catalog
├── backends/                           # Auto-detected or --card selected hardware backends
│   ├── base.py                         # Pluggable HardwareBackend interface
│   ├── musa_s5000.py                   # Moore Threads MTT S5000 (mp_31) — delegates to s5000_opt
│   ├── ppu_810e.py                     # Alibaba T-Head Zhenwu 810E (ppu_10) — delegates to ppu_opt
│   ├── musa_s4000.py                   # Moore Threads MTT S4000 (mp_22)
│   └── hygon_dcu.py                    # Hygon DCU Z100/Z100L (gfx906 / DTK 26.04)
├── data/
│   ├── mtt_s5000/{capabilities,errata,catalog}.json
│   ├── thead_zhenwu_810e/{capabilities,errata,catalog}.json
│   ├── mtt_s4000/{capabilities,errata,catalog}.json
│   └── dcu_z100/{capabilities,errata,catalog}.json
└── probes/                             # Executable static & micro probes (`static`, `mcc`, `runtime`, `ppu_probes`)
```

Adding support for another domestic GPU (e.g., Ascend 910B/910C) only requires adding `backends/<card>.py`, `data/<card>/{capabilities,errata,catalog}.json`, and optional `probes/` — the CLI contract, `cngpu.yaml` plugin protocol, and `SKILL.md` loop stay identical.

---

## Quick Start (Python >= 3.10, Zero Runtime Dependencies)

```bash
git clone https://github.com/cngpu/cngpu-kit.git
cd cngpu-kit
pip install -e . --no-build-isolation

# 1. Discover ready-made kernels & wheels for your card (auto-detected or pass --card):
cngpu cap search "batch camera" --json
cngpu --card ppu cap search "int8" --json
cngpu --card s4000 kb match "block-size 16" --json
cngpu --card dcu kb list --json

# 2. Run executable errata selftest (S5000 live-calibrated baseline diff / PPU 6-probe check):
cngpu run --gpus 1 --timeout 180 --json -- \
  cngpu selftest --diff baselines/s5000-musa520-2026-12.json --fail-on-regression --json
cngpu --card ppu selftest --json
```

---

## `mtt-s5000` Card Pack: Reusable Capabilities (`cngpu cap`)

`cngpu cap` dynamically aggregates `provides:` entries from local/installed [`cngpu.yaml`](docs/cngpu-manifest-spec.md) manifests on top of `data/mtt_s5000/capabilities.json`, probing live local availability (`available`, `python_importable`, `local_path`):

- **`cngpu/s5000-infra` (9 kernel packages + `s5000_opt`)**: `s5000-bf16-gemm`, `s5000-fp8-gemm`, `s5000-fa256-bwd`, `s5000-bsa-mp31`, `s5000-moe-fusion`, `s5000-kvcacheio`, `s5000-vmm-sleep`, `s5000-sglang-hicache`, `s5000-train-ops`, `s5000-opt-runtime`
- **`cngpu/s5000-sim-lab` (5 robotics/vision stacks)**: `s5000-warp-wheel`, `s5000-batch-camera` (118,896 FPS native `mp_31` SMEM-BVH2 + LiDAR), `s5000-dist-rl` (8-GPU MCCL), `s5000-pbr-replicator`, `s5000-viser-3d`
- **Community S5000 repos (4 stacks)**: `s5000-cycles-pbr` (`Hsch22/cycles_musa`), `s5000-commx` (`Hsch22/commx_musa`), `s5000-deepinfer-mxfp4` (`Hsch22/deepinfer_musa`), `s5000-specserve` (`Hsch22/specserve_musa`)

When `s5000-infra` (`s5000_opt`) is installed in the same Python environment, `cngpu doctor`, `cngpu profile`, and `cngpu opt` delegate directly to `s5000_opt` as the single source of truth (falling back cleanly to built-in stdlib implementations when absent).

---

## Live Errata Baseline on MTT S5000 (`MUSA 5.2.0-server`, Dec 2026)

Archived snapshot: [`baselines/s5000-musa520-2026-12.json`](baselines/s5000-musa520-2026-12.json) (**14.6 s**, `9 present / 0 absent / 10 skipped / 2 inconclusive`, 0 MiB leftover VRAM; `S5000-SIM-001` stitched from the `warp-lang==1.21.0.dev0+musa52.mp31` robotics venv as noted in `environment.probe_envs`).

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
| 10 entries | `none` | `skipped` (multi-node, full-model, or uncalibrated repros — 4 retry candidates via `--experimental`, excluded from main counts; see [QUESTIONS.md](QUESTIONS.md)) | 0 ms | `cngpu fix show <ID>` still works |

---

## Commands (All Support `--json` and Human-Readable Output)

| Command | Purpose |
|---|---|
| **`cngpu cap {search,show,check} --json`** | Find reusable per-card kernels/wheels by task, check live local availability, and get install + minimal code snippet + verify commands. |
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

Apache-2.0 — see [LICENSE](LICENSE).
