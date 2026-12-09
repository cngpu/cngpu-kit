# `cngpu-kit` — Agent-Native Infra CLI for Chinese Domestic GPUs (MTT S5000)

Traditional GPU developer tools (profilers, trace viewers, system monitors, compiler logs) were designed for humans looking at GUIs or scrolling through 50,000 lines of logs. When AI coding agents (Claude Code, Codex, Antigravity/Gemini) work on domestic GPU clusters like **Moore Threads MTT S5000 (`mp_31`, MUSA 5.2+)**, those human-centric tools burn context windows, cause multi-agent GPU collisions, and force every agent to rediscover known silicon quirks from scratch.

**`cngpu-kit`** wraps the verified tooling and hard-won silicon knowledge across the **[cngpu.org](https://cngpu.org/)** S5000 ecosystem (`s5000-infra`, `s5000-sim-lab`, `cycles_musa`, `commx_musa`, `deepinfer_musa`, `specserve_musa`) into **one zero-dependency pure-Python CLI (`cngpu`)** plus drop-in agent instructions (`SKILL.md` / `AGENTS.md`).

---

## Why Both CLI + `SKILL.md`?

- **CLI (`cngpu ... --json`)** = the agent's **hands & sensors** on the GPU server: bounded structured JSON output, semantic exit codes (`0/1/2/3/4/124`), automatic `flock` GPU leases, process-group timeout reaping, and VRAM-back-to-zero verification.
- **`SKILL.md` / `AGENTS.md`** = the agent's **playbook**: drop it into Claude Code, Codex, or Antigravity so the agent immediately knows the closed loop (`doctor → kb match → run → profile → inspect-elf → bench-ab`) without prompting.

---

## Install (Zero Runtime Dependencies, Python >= 3.10)

```bash
git clone https://github.com/cngpu/cngpu-kit.git
cd cngpu-kit
pip install -e . --no-build-isolation
# Or run without installing:
PYTHONPATH=. python3 -m cngpu_kit doctor --json
```

---

## Commands (All Support `--json` and Human-Readable Output)

| Command | Replaces | What It Gives the Agent |
|---|---|---|
| **`cngpu doctor --json`** | Manual `mthreads-gmi` / `dmesg` / `ibstat` / `ldd` | Idle/busy GPU map, MUSA 5.2 libs & VMM/DMA-BUF/RDMA driver attrs, safe `/proc/modules` `mt_peermem` check, RoCE HCAs, EGL/headless detection, ABI probes (`libmusart.so.4`), and verified `mp_31` hardware invariants. |
| **`cngpu run --gpus N --timeout T --json -- <cmd>`** | Ad-hoc `MUSA_VISIBLE_DEVICES` + `timeout` | Advisory `flock` GPU lease (multi-agent collision-free), isolated `MUSA_VISIBLE_DEVICES`, optional `--clean-warp-cache` & `--disable-egl`, process-group watchdog (`SIGTERM → 5s → SIGKILL`), peak VRAM + host RSS leak-slope detection, and post-exit VRAM reclamation check. |
| **`cngpu profile [--trace f.json \| -- script.py] --json`** | Nsight / MUPTI GUI / Chrome Trace viewer | Top-K GPU kernels + automatic S5000 bottleneck diagnosis (`EAGER_LAUNCH_CLIFF`, `GRAPH_CAP_APPROACHING_1900`, `UNFUSED_SWIGLU_FP8_QUANT`, `UNFUSED_RMSNORM_FP8_QUANT`, `SERIALIZED_P2P_COPY`) linked to KB IDs. |
| **`cngpu inspect-elf <paths...> [--strict] --json`** | Manual `llvm-nm` + `readelf` | Pure-stdlib ELF64 `MTGPU` `.note` MessagePack decoder + `llvm-nm -C` + `.cu` return-type parser. Detects `mcc 5.2` `NONINLINED_BOOL_*`, `NONINLINED_TRAILING_PTR_SPILL`, and `REG240_SPILL_FAULT` hazards (automatically skips host x86-64/ARM64 `.so` files). |
| **`cngpu bench-ab --baseline A --candidate B --json`** | Manual timing loops | Warm-cache interleaved (`A,B,B,A`) A/B benchmarking with median/mean/P95/stdev/speedup over wall time or `--metric-regex`. |
| **`cngpu kb {list,show,match} --json`** | Searching 6 repos & blogs | Instant offline matcher over **21 hardware-verified MTT S5000 errata & recipes** distilled from all 6 verified `cngpu.org` S5000 repositories. |
| **`cngpu catalog [--scope ...] [--framework ...] --json`** | Browsing static links | Structured index of verified MTT S5000 open-source repos and official upstream stack. |

---

## Semantic Exit Codes

| Code | Meaning |
|---:|---|
| `0` | Success (`ok` or non-blocking `warn`) |
| `1` | Generic execution / argument error |
| `2` | Hardware, environment, or GPU lease gate failed (`doctor --require-gpu`, busy/locked GPU) |
| `3` | Correctness or parity check failed |
| `4` | Critical ELF ABI / register-spill hazard detected (`inspect-elf --strict`) |
| `124` | Timeout triggered and process group reaped (`run --timeout`) |

---

## Ecosystem Covered (MTT S5000 Backend v0.1)

`cngpu-kit` does **not** merge domain repositories into a monolith; each repository stays independent while `cngpu-kit` unifies diagnostics, execution guardrails, and verified errata across:
- [cngpu/s5000-infra](https://github.com/cngpu/s5000-infra) — LLM inference, FP8/BF16 kernels, KV offload, Mooncake IPC, VMM RL sleep-mode
- [cngpu/s5000-sim-lab](https://github.com/cngpu/s5000-sim-lab) — GPU robotics sim & RL (`warp-musa`, `mujoco_warp`, `mjlab`, 118k FPS SMEM-BVH2 vision, Replicator)
- [Hsch22/cycles_musa](https://github.com/Hsch22/cycles_musa) — Unmodified Blender Cycles GPU path tracing & 12 `mcc 5.2` compiler fixes
- [Hsch22/commx_musa](https://github.com/Hsch22/commx_musa) — Multi-node MT2/RoCE runtime, zero-MP Copy Engine overlap, 12-Gate preflight & watchdog
- [Hsch22/deepinfer_musa](https://github.com/Hsch22/deepinfer_musa) — MXFP4 TCE MoE, Mooncake PD disaggregation, `MUSA_USERQ=auto` guardrail
- [Hsch22/specserve_musa](https://github.com/Hsch22/specserve_musa) — Trillion-parameter MoE, adaptive 16-GPU TP-AR, WMMA FP32 routing, `O_DIRECT` NVMe cache

Pluggable backends (`cngpu_kit/backends/`) make adding other domestic GPUs (T-Head Zhenwu PPU, Ascend, Hygon DCU, MTT S4000) straightforward while keeping the exact same agent JSON contract.

## License

Apache-2.0 — see [LICENSE](LICENSE).
