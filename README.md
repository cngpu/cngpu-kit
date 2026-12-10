# `cngpu-kit` — Executable Errata Matrix & Unified Agent-Native GPU Infra CLI (MTT S5000)

Traditional GPU developer tools (profilers, trace viewers, release-note errata prose) were built for humans reading GUIs and PDFs. Wrapping `smi` and profilers into CLI/JSON is now table stakes — what makes domestic GPU engineering genuinely painful is **21 hard-won silicon, compiler, driver, and runtime quirks** that every engineer and AI agent has to rediscover by hand across SDK upgrades.

**`cngpu-kit`** turns those 21 verified MTT S5000 (`mp_31`, MUSA 5.2+) errata from **prose into executable probes and executable fixes**, wrapped inside a **single zero-dependency CLI (`cngpu`)** + drop-in agent playbook (`SKILL.md` / `AGENTS.md`):
- **`cngpu selftest`**: runs calibrated static & micro-reproducers against your live host/SDK and emits a **4-state version matrix** (`present` / `absent` / `skipped` / `inconclusive`) stamped with exact driver, `mcc`, `mthreads-gmi`, and `musa_toolkits` version coordinates. **`skipped` is never folded into `absent`, and uncalibrated probes cannot emit `absent` (the aggregation gate automatically downgrades them to `inconclusive`).**
- **`cngpu fix {show,apply,verify}`**: turns each errata fix into executable `env` vars, compiler `build_flags`, or `s5000-infra`/`s5000-sim-lab` git patches — and `fix verify` re-runs the probe to confirm `present → absent`.
- **Zero-duplication delegation**: when domain repos like [cngpu/s5000-infra](https://github.com/cngpu/s5000-infra) (`s5000_opt`) are installed, `cngpu doctor`, `cngpu profile`, and `cngpu opt` delegate directly to them instead of maintaining drifting copies.

---

## Live Baseline Matrix on MTT S5000 (`MUSA 5.2.0-server`, Dec 2026)

Archived snapshot: [`baselines/s5000-musa520-2026-12.json`](baselines/s5000-musa520-2026-12.json) (full 21-entry run completed in **14.6 s**, `9 present / 0 absent / 10 skipped / 2 inconclusive`, 0 MiB leftover VRAM; `S5000-SIM-001` stitched from the `warp-lang==1.21.0.dev0+musa52.mp31` robotics venv as noted in `environment.probe_envs`):

| KB ID | Suite | Live Verdict (MUSA 5.2.0) | Runtime | `cngpu fix verify` |
|---|---|---|---:|---|
| `S5000-ABI-001` | `static` | **`present`** (`deep_ep` / `mooncake.engine` link `libmusart.so.4`) | 4.05 s | `patches/0003`, `patches/0005` |
| `S5000-LLM-001` | `static` | **`present`** (`vllm_musa` missing auto MUSA graph-cap guard) | 6 ms | `present → absent` (`S5000_OPT_ENABLE=1`) |
| `S5000-LLM-002` | `static` | **`present`** (`musa_allreduce_rms_fusion.py` omits `meta['val']`) | 11 ms | `present → absent` (`S5000_OPT_ENABLE=1`) |
| `S5000-LLM-004` | `runtime` | **`present`** (`muIpcGetMemHandle` base+1MiB reopened at base+0) | 369 ms | `patches/0005` (`muMemGetAddressRange_v2`) |
| `S5000-LLM-005` | `runtime` | **`present`** (`muMemCreate` recycled page dirty: `1021/1024` non-zero) | 221 ms | `S5000_OPT_ENABLE=1` (`zero_async`) |
| `S5000-MCC-002` | `mcc` | **`present`** (non-inlined trailing 64-bit pointer ABI fault) | 8.82 s | **`present → absent`** (`rc=0, out=135`) |
| `S5000-MCC-006` | `mcc` | **`present`** (LLVM 14 SimplifyCFG hoisted `__activemask()`: `0xffffffff`) | 834 ms | **`present → absent`** (`0x0000ffff / 0xffff0000`) |
| `S5000-TEX-001` | `static` | **`present`** (`MAXIMUM_TEXTURE2D_LINEAR_PITCH = 65408 < 65536`) | 30 ms | Promote to `MU_RESOURCE_TYPE_ARRAY` |
| `S5000-SIM-003` | `static` | **`present`** (MUSA 5.2.0-server missing EGL/Vulkan GPU ICD) | 19 ms | **`present → absent`** (`MUJOCO_GL=disable`) |
| `S5000-COMM-002` | `static` | `inconclusive` (`mt_peermem` loaded; container `dmesg` lacks boot ts; uncalibrated so never emits `absent`) | 2 ms | Safe `/proc/modules` check (never reads sysfs) |
| `S5000-SIM-001` | `runtime` | `inconclusive` (synthetic fixed/varied-size Warp loops stayed `+0.0 MiB` on both arms; uncalibrated — moved to `--experimental`, see [QUESTIONS.md](QUESTIONS.md)) | 560 ms | `WARP_MUSA_DISABLE_MEMPOOL=1` |
| 10 entries | `none` | `skipped` (multi-node, full-model, or uncalibrated repros — 4 retry candidates available via `--experimental`, excluded from main counts; see [QUESTIONS.md](QUESTIONS.md)) | 0 ms | `cngpu fix show <ID>` still works |

---

## Cross-Version Diffing After a MUSA SDK Upgrade (e.g. MUSA 5.2 → 5.3)

Whenever Moore Threads ships a new MUSA driver or toolkit (e.g. MUSA 5.3.0), run one command against the archived baseline to see **which known bugs were fixed and whether anything regressed**:

```bash
# 1. Run selftest on the upgraded node, save a new snapshot, and diff against 5.2.0:
cngpu run --gpus 1 --timeout 180 --json -- \
  cngpu selftest \
    --out baselines/s5000-musa530.json \
    --diff baselines/s5000-musa520-2026-12.json \
    --fail-on-regression \
    --json
```

The JSON `facts.diff` block immediately answers:
- `fixed`: errata that flipped **`present → absent`** on the new SDK
- `regressed`: errata that flipped **`absent → present`** (exits code `3` with `--fail-on-regression`)
- `still_present`: errata still requiring `cngpu fix apply`
- `environment_diff`: exact changed `driver_version`, `mcc_version`, `musa_sdk_version`, and `kernel`

---

## Single Entry Point: Installed Repos → Unlocked Capabilities

| Installed Repo | What It Unlocks Inside `cngpu` |
|---|---|
| **`cngpu/cngpu-kit`** *(standalone, zero deps)* | `selftest` (executable errata matrix + `--diff`), `fix {show,apply,verify}`, `doctor` (builtin), `run` (flock GPU lease + process-group reaper), `profile --trace`, `inspect-elf` (MTGPU ELF + `__CLANG_OFFLOAD_BUNDLE__`), `bench-ab`, `verify-media`, `kb` (21 errata), `catalog` |
| **`+ cngpu/s5000-infra`** (`s5000_opt` + `cngpu.yaml`) | `doctor` delegates deep MUSA/RDMA/ABI/JIT checks to `s5000_opt.doctor`; `profile` delegates PyTorch MUSA profiling to `s5000_opt.profiler`; `opt {status,check,enable,graph-budget}` drives `S5000_OPT_ENABLE=1` & graph budgeting; `fix apply --patch-target` resolves `patches/0001–0005` locally |
| **`+ cngpu/s5000-sim-lab`** (`cngpu.yaml`) | Auto-discovered via `cngpu.yaml`; resolves `warp-musa` patch `0006` for `cngpu fix`, plus `run --disable-egl --clean-warp-cache`, `inspect-elf --strict`, and `verify-media` |
| **Any repo with `cngpu.yaml`** | Auto-discovered by `cngpu catalog` via `--manifest-dir`, `CNGPU_MANIFEST_PATHS`, `./cngpu.yaml`, or editable installs (see [docs/cngpu-manifest-spec.md](docs/cngpu-manifest-spec.md)) |

---

## Install (Python >= 3.10, Zero Runtime Dependencies)

```bash
git clone https://github.com/cngpu/cngpu-kit.git
cd cngpu-kit
pip install -e . --no-build-isolation
```

---

## Commands (All Support `--json` and Human-Readable Output)

| Command | Purpose |
|---|---|
| **`cngpu selftest [--suite static\|mcc\|runtime] [--experimental] [--out f] [--diff base.json] --json`** | Run executable errata probes, emit 4-state version matrix with full SDK coordinates, and diff across MUSA upgrades (`--experimental` runs 4 uncalibrated retry candidates in a separate block excluded from main counts). |
| **`cngpu fix {show,apply,verify} <ID> [--patch-target DIR] [-- cmd...] --json`** | Show or apply executable `env` / `build_flags` / git patches, and verify `present → absent`. |
| **`cngpu doctor [--quick] [--require-gpu] --json`** | Delegates to `s5000_opt.doctor` when installed (builtin stdlib fallback). Consistent severity/status/exit-code contract. |
| **`cngpu opt {status,check,enable,graph-budget} --json`** | Inspect/verify `s5000_opt` bootstrap hooks and compute rotation-free MUSA Graph budgets (`<= 1,750`). |
| **`cngpu run --gpus N --timeout T --json -- <cmd>`** | Advisory `flock` GPU lease, isolated `MUSA_VISIBLE_DEVICES`, full process-group watchdog (`SIGTERM → 5s → SIGKILL`), RSS/VRAM monitoring, post-exit VRAM reclamation check. |
| **`cngpu profile [--trace f.json \| -- script.py] --json`** | Delegates to `s5000_opt.profiler` when installed; isolates FD 1 stdout; flags S5000 bottlenecks with KB IDs. |
| **`cngpu inspect-elf <paths...> [--strict] --json`** | Pure-stdlib MTGPU ELF `.note` MessagePack + `mcc 5.2` `__CLANG_OFFLOAD_BUNDLE__` + `llvm-nm` ABI/spill auditor. |
| **`cngpu bench-ab --baseline A --candidate B [--gpu-ids ...] --json`** | Warm-cache interleaved (`A,B,B,A`) A/B benchmarking with `flock` leases and median/P95/stdev/speedup. |
| **`cngpu verify-media <files...> --json`** | Programmatic quality gate for headless PNG/MP4/GIF renders & rollout videos. |
| **`cngpu kb {list,show,match} --json`** | Instant offline search over 21 S5000 errata (`verified_by: local-hw \| upstream-reported`). |
| **`cngpu catalog [--manifest-dir DIR] --json`** | Dynamic aggregation of `cngpu.yaml` manifests + built-in 6-repo S5000 catalog. |

### Advisory Lease Caveat (`cngpu run` / `cngpu bench-ab`)
- GPU leases use `flock` files under `/tmp/cngpu-leases` (`chmod 0o777` when newly created; override with `--lease-dir`).
- Leases are **advisory**: they prevent collisions among cooperating `cngpu` agents, not raw `python train.py` outside `cngpu`, and the initial `is_idle` VRAM check has a small TOCTOU window against external processes.

---

## Semantic Exit Codes

| Code | Meaning |
|---:|---|
| `0` | Success (`status: "ok"` or non-blocking `status: "warn"`) |
| `1` | Generic execution, media validation, argument, or unhandled runtime error (always JSON with `--json`) |
| `2` | Hardware, environment, `opt check`, or GPU lease gate failed (`doctor` with any `error` anomaly, busy/locked GPU) |
| `3` | Verification or regression check failed (`fix verify` still `present`, `selftest --diff --fail-on-regression`) |
| `4` | Critical ELF ABI / register-spill / truncated-bundle hazard (`inspect-elf --strict`) |
| `124` | Timeout triggered and full process group reaped (`run` / `bench-ab` / `fix apply`) |

---

## Roadmap
- Add calibrated minimal reproducers for the 4 downgraded compiler/runtime errata listed in [QUESTIONS.md](QUESTIONS.md) once compact deterministic triggers are confirmed.
- Add additional domestic GPU backends (`cngpu_kit/backends/`) and `cngpu.yaml` manifests from community repositories.

## License

Apache-2.0 — see [LICENSE](LICENSE).
