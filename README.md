# `cngpu-kit` — Unified Agent-Native Infra CLI for Chinese Domestic GPUs (MTT S5000)

Traditional GPU developer tools (profilers, trace viewers, system monitors, compiler logs) were built for humans reading GUIs or scrolling through 50,000-line logs. And as domestic GPU ecosystems grow, capabilities scatter across multiple standalone repositories.

**`cngpu-kit`** is the **single control-plane CLI (`cngpu`)** plus drop-in agent playbook (`SKILL.md` / `AGENTS.md`) that unifies them without merging domain repositories into a monolith:
- **Zero-dependency standalone core** (`Python >= 3.10` stdlib only): works out of the box on any host.
- **Automatic capability delegation**: when domain packages like `s5000_opt` ([cngpu/s5000-infra](https://github.com/cngpu/s5000-infra)) are installed, `cngpu doctor`, `cngpu profile`, and `cngpu opt` delegate directly to them as the single source of truth — never maintaining drifting duplicate implementations.
- **`cngpu.yaml` plugin manifests**: repositories drop a small [cngpu.yaml](docs/cngpu-manifest-spec.md) at their root so `cngpu catalog` dynamically aggregates installed & local repos and shows which commands each unlocks.

---

## Single Entry Point: Installed Repos → Unlocked Capabilities

| Installed Repo | What It Unlocks Inside `cngpu` |
|---|---|
| **`cngpu/cngpu-kit`** *(standalone, zero deps)* | `cngpu doctor` (lightweight builtin), `cngpu run` (GPU leases, timeout reaper, RSS/VRAM watch), `cngpu profile --trace`, `cngpu inspect-elf` (MTGPU ELF + `__CLANG_OFFLOAD_BUNDLE__`), `cngpu bench-ab`, `cngpu verify-media`, `cngpu kb` (21 S5000 errata), `cngpu catalog` |
| **`+ cngpu/s5000-infra`** (`s5000_opt` + `cngpu.yaml`) | `cngpu doctor` delegates deep MUSA/RDMA/ABI/JIT diagnostics to `s5000_opt.doctor`; `cngpu profile` delegates PyTorch MUSA profiling & bottleneck classifiers to `s5000_opt.profiler`; **`cngpu opt {status,check,enable,graph-budget}`** drives `S5000_OPT_ENABLE=1`, vLLM/SGLang/VeOmni bootstrap verification, and MUSA Graph budget planning (`s5000_opt.graph_budget`) |
| **`+ cngpu/s5000-sim-lab`** (`cngpu.yaml`) | Registered via manifest; pair `cngpu run --disable-egl --clean-warp-cache`, `cngpu inspect-elf <warp-cache> --strict`, and `cngpu verify-media` for zero-EGL robotics RL & PBR Replicator outputs |
| **Any repo with `cngpu.yaml`** | Auto-discovered by `cngpu catalog` via `--manifest-dir`, `CNGPU_MANIFEST_PATHS`, `./cngpu.yaml`, or editable Python installs (see [docs/cngpu-manifest-spec.md](docs/cngpu-manifest-spec.md)) |

---

## Why Both CLI + `SKILL.md`?

- **CLI (`cngpu ... --json`)** = the agent's **hands & sensors**: bounded JSON envelope (even on unexpected runtime exceptions — `main()` catches unhandled errors and returns structured JSON instead of raw tracebacks), semantic exit codes, advisory GPU leases, process-group reaping, and ELF/media checks.
- **`SKILL.md` / `AGENTS.md`** = the agent's **playbook**: drop it into Claude Code, Codex, or Antigravity so the agent follows the closed loop (`doctor → kb match → opt → run → profile → inspect-elf → bench-ab → verify-media`) automatically.

---

## Install (Python >= 3.10, Zero Runtime Dependencies)

```bash
git clone https://github.com/cngpu/cngpu-kit.git
cd cngpu-kit
pip install -e . --no-build-isolation

# Optional: install s5000-infra in the same env so doctor/profile/opt delegate to s5000_opt:
# pip install -e /path/to/s5000-infra --no-deps --no-build-isolation
```

---

## Commands (All Support `--json` and Human-Readable Output)

| Command | What It Gives the Agent |
|---|---|
| **`cngpu doctor [--quick] [--require-gpu] --json`** | Delegates to `s5000_opt.doctor` when installed (falls back to builtin stdlib). Reports idle/busy GPUs, MUSA 5.2 libs, VMM/DMA-BUF/RDMA attrs, safe `/proc/modules` `mt_peermem`, RoCE HCAs, headless EGL, ABI probes, JIT cache health, and `mp_31` invariants. |
| **`cngpu opt {status,check,enable,graph-budget} --json`** | Inspects `s5000_opt` hooks & env flags, verifies `s5000_opt.bootstrap.activate()` + vLLM/SGLang/VeOmni patch imports, emits `eval "$(cngpu opt enable --layers 48)"` exports, and plans rotation-free MUSA Graph budgets (`<= 1,750` safe cap). |
| **`cngpu run --gpus N --timeout T --json -- <cmd>`** | Advisory `flock` GPU lease, isolated `MUSA_VISIBLE_DEVICES`, optional `--clean-warp-cache` & `--disable-egl`, full process-group watchdog (`SIGTERM → 5s → SIGKILL` including orphan grandchildren), lightweight single-call VRAM & RSS slope monitoring, and post-exit VRAM reclamation check. |
| **`cngpu profile [--trace f.json \| -- script.py] --json`** | Delegates to `s5000_opt.profiler` when installed (builtin fallback otherwise), isolates native FD 1 stdout so `--json` is never corrupted, and diagnoses `EAGER_LAUNCH_CLIFF`, `UNFUSED_SWIGLU_FP8_QUANT`, `UNFUSED_RMSNORM_FP8_QUANT`, and `SERIALIZED_P2P_COPY`. |
| **`cngpu inspect-elf <paths...> [--strict] --json`** | Pure-stdlib ELF64 `MTGPU` `.note` MessagePack + `mcc 5.2` `__CLANG_OFFLOAD_BUNDLE__` unbundler + `llvm-nm -C` + `.cu`/`.mu` return-type parser. Detects `NONINLINED_BOOL_*`, `NONINLINED_TRAILING_PTR_SPILL`, `REG240_SPILL_FAULT`, and truncated offload bundles. |
| **`cngpu bench-ab --baseline A --candidate B --json`** | Warm-cache interleaved (`A,B,B,A`) A/B benchmarking with `flock` GPU leasing (`--gpu-ids`), process-group timeout reaping, and median/mean/P95/stdev/speedup summary. |
| **`cngpu verify-media <files...> --json`** | Programmatic quality gate for headless renders & rollout videos (PNG IHDR + pixel variance/blank detection; MP4/GIF `ffprobe` codec, `yuv420p`, resolution, frame count). |
| **`cngpu kb {list,show,match} --json`** | Instant offline matcher over **21 S5000 errata & recipes** (each tagged `verified_by: local-hw | upstream-reported`) distilled from all 6 verified `cngpu.org` S5000 repos. |
| **`cngpu catalog [--manifest-dir DIR] --json`** | Dynamically aggregates `cngpu.yaml` manifests over the built-in 6-repo S5000 index, showing `source`, `installed`, and `unlocks_commands`. |

### Advisory Lease Caveat (`cngpu run` / `cngpu bench-ab`)
- GPU leases use `flock` files under `/tmp/cngpu-leases` (`chmod 0o1777` for multi-user shared hosts; override with `--lease-dir`).
- Leases are **advisory**: they prevent collisions among cooperating `cngpu` agents, but cannot block a human or script running raw `python train.py` outside `cngpu`. The initial `is_idle` VRAM pre-check also has a small TOCTOU window if an external non-`cngpu` process allocates VRAM simultaneously.

---

## Semantic Exit Codes

| Code | Meaning |
|---:|---|
| `0` | Success (`status: "ok"` or non-blocking `status: "warn"`) |
| `1` | Generic execution, media validation, argument, or unhandled runtime error |
| `2` | Hardware, environment, `opt check`, or GPU lease gate failed (`doctor` with any `error` anomaly, busy/locked GPU) |
| `3` | Correctness or parity check failed |
| `4` | Critical ELF ABI / register-spill / truncated-bundle hazard (`inspect-elf --strict`) |
| `124` | Timeout triggered and full process group reaped (`run` / `bench-ab`) |

---

## License

Apache-2.0 — see [LICENSE](LICENSE).
