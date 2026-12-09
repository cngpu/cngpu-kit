# `cngpu.yaml` Manifest Specification (`cngpu-manifest/v1`)

`cngpu.yaml` lets any domestic GPU infrastructure repository plug into `cngpu` as a capability provider **without merging repositories into a monolith**.

Place `cngpu.yaml` at the root of your repository. `cngpu catalog` automatically discovers manifests from:

1. `--manifest-dir <DIR>` (scans `<DIR>/cngpu.yaml` and immediate child directories `<DIR>/*/cngpu.yaml`)
2. `CNGPU_MANIFEST_PATHS` (colon-separated files or directories)
3. Current working directory (`./cngpu.yaml`)
4. Editable / installed Python ecosystem packages (e.g. `s5000_opt` -> `<repo>/cngpu.yaml`)

## Schema

```yaml
schema_version: cngpu-manifest/v1
name: s5000-infra
repo: https://github.com/cngpu/s5000-infra
hardware: mtt-s5000
status: verified
summary: One-line summary of what this repository provides.
scope:
  - inference
  - fused-kernels
  - kv-cache
frameworks:
  - vLLM
  - SGLang
  - PyTorch (torch_musa)
capabilities:
  python_package: s5000_opt
  env_enable: S5000_OPT_ENABLE=1
  doctor_provider: s5000_opt.doctor:run_doctor
  profiler_provider: s5000_opt.profiler:profile_script
  graph_budget_provider: s5000_opt.graph_budget:plan_musa_cudagraph_config
  unlocks_commands:
    - cngpu doctor (delegates deep MUSA/RDMA/ABI/JIT checks to s5000_opt)
    - cngpu profile (delegates PyTorch MUSA profiling & classifiers to s5000_opt)
    - cngpu opt status|check|enable|graph-budget
```

## Notes

- Keep `cngpu.yaml` in the simple key/value + 1-level map/list subset above so `cngpu-kit` can parse it with zero third-party YAML dependency.
- Uninstalled repositories remain visible in `cngpu catalog` with `installed: false` so an Agent knows which repository to install to unlock a capability.
