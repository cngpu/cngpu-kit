# `cngpu.yaml` Manifest Specification (`cngpu-manifest/v1`)

`cngpu.yaml` lets any domestic GPU infrastructure repository plug into `cngpu` (`cngpu catalog` and `cngpu cap`) **without merging repositories into a monolith**.

Place `cngpu.yaml` at the root of your repository. `cngpu` discovers manifests from:
1. `--manifest-dir <DIR>` (`<DIR>/cngpu.yaml` and immediate child directories `<DIR>/*/cngpu.yaml`)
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
frameworks:
  - vLLM
  - PyTorch (torch_musa)
capabilities:
  python_package: s5000_opt
  env_enable: S5000_OPT_ENABLE=1
  unlocks_commands:
    - cngpu doctor (delegates deep MUSA/RDMA/ABI/JIT checks to s5000_opt)
provides:
  - id: s5000-fp8-gemm
    name: Pure C++/LLVM IR Blockwise FP8 GEMM (fp8_gemm)
    tasks: [gemm, fp8, deepgemm, wgrad, kernel]
    repo_path: kernels/fp8_gemm
    python_module: kernels.fp8_gemm
    verify_cmd: python3 kernels/fp8_gemm/verify_release_12shapes.py
```

## Notes

- Keep `cngpu.yaml` in the simple key/value + map/list subset above so `cngpu-kit` parses it with zero third-party YAML dependency.
- `hardware` scopes `provides:` entries to the matching card pack (e.g. `mtt-s5000`, `ascend-910b`, `zhenwu-ppu`).
