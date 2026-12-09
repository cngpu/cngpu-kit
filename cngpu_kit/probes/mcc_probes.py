"""Minimal MUSA `mcc` compiler micro-reproducers (<65 lines each, <25s, strict 4-state)."""
from __future__ import annotations

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Any

from ..commands.inspect_elf import extract_offload_device_elfs, parse_mtgpu_note_metadata
from ..commands.run import _terminate_process_group
from .base import (
    VERDICT_ABSENT,
    VERDICT_INCONCLUSIVE,
    VERDICT_PRESENT,
    VERDICT_SKIPPED,
    ProbeResult,
    register_probe,
)


def _find_mcc() -> str | None:
    musa_mcc = Path(os.environ.get("MUSA_HOME", "/usr/local/musa")) / "bin" / "mcc"
    if musa_mcc.is_file() and os.access(musa_mcc, os.X_OK):
        return str(musa_mcc)
    return shutil.which("mcc")


def _has_gpu() -> bool:
    if Path("/dev/musa0").exists():
        return True
    gmi = shutil.which("mthreads-gmi")
    if not gmi:
        return False
    try:
        proc = subprocess.run([gmi, "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, timeout=4.0, check=False)
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def _extra_build_flags() -> list[str]:
    raw = os.environ.get("CNGPU_PROBE_BUILD_FLAGS", "").strip()
    return shlex.split(raw) if raw else []


def _run_timed(cmd: list[str], timeout_s: float) -> tuple[int, str, str, bool, float]:
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return proc.returncode or 0, out, err, False, (time.monotonic() - t0) * 1000.0
    except subprocess.TimeoutExpired:
        _terminate_process_group(proc, grace_s=2.0)
        try:
            out, err = proc.communicate(timeout=1.0)
        except subprocess.TimeoutExpired:
            out, err = "", ""
        return 124, out, err, True, (time.monotonic() - t0) * 1000.0


def _compile_and_run_mu(
    src: str,
    *,
    extra_flags: list[str],
    compile_timeout: float,
    run_timeout: float,
) -> tuple[dict[str, Any], str | None]:
    mcc = _find_mcc()
    if not mcc:
        return {}, "mcc_missing"
    with tempfile.TemporaryDirectory(prefix="cngpu-mcc-") as td:
        mu_path = Path(td) / "repro.mu"
        exe_path = Path(td) / "repro"
        mu_path.write_text(src, encoding="utf-8")
        cmd = [mcc, "--offload-arch=mp_31", "-O3", *extra_flags, str(mu_path), "-o", str(exe_path)]
        rc, out, err, timed_out, comp_ms = _run_timed(cmd, compile_timeout)
        if timed_out:
            return {"stage": "compile", "timed_out": True, "compile_ms": round(comp_ms, 1)}, None
        if rc != 0:
            return {"stage": "compile", "rc": rc, "stderr": err[-400:], "compile_ms": round(comp_ms, 1)}, None
        rrc, rout, rerr, rto, run_ms = _run_timed([str(exe_path)], run_timeout)
        return {
            "stage": "run",
            "compile_ms": round(comp_ms, 1),
            "run_ms": round(run_ms, 1),
            "rc": rrc,
            "timed_out": rto,
            "stdout": rout.strip(),
            "stderr": rerr.strip()[-400:],
        }, None


_MU_NONINLINED_BOOL = r"""
#include <cstdio>
#include <musa_runtime.h>
#ifndef CNGPU_NOINLINE
#define CNGPU_NOINLINE __attribute__((noinline))
#endif
CNGPU_NOINLINE __device__ bool check_gt(float x) {
    return x > 1.5f;
}
__global__ void k(const float* in, int* out) {
    int i = threadIdx.x;
    if (i < 8) out[i] = check_gt(in[i]) ? 1 : 0;
}
int main() {
    float h_in[8] = {0.0f, 2.0f, 3.0f, 1.0f, 5.0f, -1.0f, 2.5f, 0.5f};
    int h_out[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
    float* d_in = nullptr; int* d_out = nullptr;
    musaMalloc(&d_in, sizeof(h_in)); musaMalloc(&d_out, sizeof(h_out));
    musaMemcpy(d_in, h_in, sizeof(h_in), musaMemcpyHostToDevice);
    k<<<1, 8>>>(d_in, d_out);
    musaError_t e = musaDeviceSynchronize();
    musaMemcpy(h_out, d_out, sizeof(h_out), musaMemcpyDeviceToHost);
    printf("rc=%d out=%d,%d,%d,%d,%d,%d,%d,%d\n", (int)e,
           h_out[0],h_out[1],h_out[2],h_out[3],h_out[4],h_out[5],h_out[6],h_out[7]);
    musaFree(d_in); musaFree(d_out);
    return (int)e;
}
"""


@register_probe("micro_mcc_noninlined_bool")
def probe_mcc_noninlined_bool(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    t0 = time.monotonic()
    kb_id = str(entry.get("id", "S5000-MCC-001"))
    if not _find_mcc() or not _has_gpu():
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_SKIPPED, (time.monotonic() - t0) * 1000.0, "mcc or MTT S5000 GPU unavailable.")

    flags = _extra_build_flags()
    res, err_tag = _compile_and_run_mu(_MU_NONINLINED_BOOL, extra_flags=flags, compile_timeout=min(15.0, timeout_s), run_timeout=8.0)
    elapsed = (time.monotonic() - t0) * 1000.0
    if err_tag or res.get("stage") != "run":
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_INCONCLUSIVE, elapsed, f"Compile failed: {res.get('stderr', err_tag)}", res)
    if res.get("timed_out"):
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_PRESENT, elapsed, "Non-inlined bool kernel timed out on GPU.", res)
    stdout = res.get("stdout", "")
    expected = "rc=0 out=0,1,1,0,1,0,1,0"
    if expected in stdout:
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_ABSENT, elapsed, f"Non-inlined bool helper returned exact values ({stdout}).", {**res, "flags": flags})
    return ProbeResult(kb_id, "mcc", "micro", VERDICT_PRESENT, elapsed, f"Non-inlined bool miscompiled: got `{stdout}`, expected `{expected}`.", {**res, "flags": flags})


_MU_TRAILING_PTR = r"""
#include <cstdio>
#include <musa_runtime.h>
#ifndef CNGPU_NOINLINE
#define CNGPU_NOINLINE __attribute__((noinline))
#endif
CNGPU_NOINLINE __device__ void write_trail(
    int a0, int a1, int a2, int a3, int a4, int a5, int a6, int a7, int a8, int a9, int* out
) {
    out[a0] = a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9;
}
__global__ void k(int* out, int seed) {
    int i = threadIdx.x;
    if (i < 4) write_trail(i, seed+1, seed+2, seed+3, seed+4, seed+5, seed+6, seed+7, seed+8, seed+9, out);
}
int main() {
    int h_out[4] = {-1, -1, -1, -1};
    int* d_out = nullptr;
    musaMalloc(&d_out, sizeof(h_out));
    musaMemset(d_out, 0, sizeof(h_out));
    k<<<1, 4>>>(d_out, 10);
    musaError_t e = musaDeviceSynchronize();
    musaMemcpy(h_out, d_out, sizeof(h_out), musaMemcpyDeviceToHost);
    printf("rc=%d out=%d,%d,%d,%d\n", (int)e, h_out[0], h_out[1], h_out[2], h_out[3]);
    musaFree(d_out);
    return (int)e;
}
"""


@register_probe("micro_mcc_trailing_ptr")
def probe_mcc_trailing_ptr(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    t0 = time.monotonic()
    kb_id = str(entry.get("id", "S5000-MCC-002"))
    if not _find_mcc() or not _has_gpu():
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_SKIPPED, (time.monotonic() - t0) * 1000.0, "mcc or MTT S5000 GPU unavailable.")

    flags = _extra_build_flags()
    res, err_tag = _compile_and_run_mu(_MU_TRAILING_PTR, extra_flags=flags, compile_timeout=min(15.0, timeout_s), run_timeout=8.0)
    elapsed = (time.monotonic() - t0) * 1000.0
    if err_tag or res.get("stage") != "run":
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_INCONCLUSIVE, elapsed, f"Compile failed: {res.get('stderr', err_tag)}", res)
    stdout = res.get("stdout", "")
    expected = "rc=0 out=135,135,135,135"
    if res.get("rc") == 0 and expected in stdout:
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_ABSENT, elapsed, f"Trailing 64-bit pointer arg passed ({stdout}).", {**res, "flags": flags})
    return ProbeResult(kb_id, "mcc", "micro", VERDICT_PRESENT, elapsed, f"Trailing pointer ABI fault/mismatch: rc={res.get('rc')}, `{stdout}`.", {**res, "flags": flags})


_MU_REG240_SPILL = r"""
#include <cstdio>
#include <musa_runtime.h>
__global__ void heavy_spill_k(const float* in, float* out, int n) {
    int i = threadIdx.x;
    float buf[64];
    #pragma unroll
    for (int j = 0; j < 64; ++j) buf[j] = in[(i + j) % n] * (1.0f + 0.01f * j);
    float acc0 = buf[0], acc1 = buf[1], acc2 = buf[2], acc3 = buf[3];
    for (int step = 0; step < 32; ++step) {
        int idx = (i * 7 + step * 3) & 63;
        float v = buf[idx];
        acc0 = fmaf(acc0, 0.99f, v + acc1 * 0.1f);
        acc1 = fmaf(acc1, 0.98f, v - acc2 * 0.1f);
        acc2 = fmaf(acc2, 0.97f, v + acc3 * 0.1f);
        acc3 = fmaf(acc3, 0.96f, v - acc0 * 0.1f);
        buf[(idx + 13) & 63] = acc0 + acc1 + acc2 + acc3;
    }
    if (i < 4) out[i] = acc0 + acc1 + acc2 + acc3 + buf[i];
}
int main() {
    float h_in[64], h_out[4] = {0,0,0,0};
    for (int i = 0; i < 64; ++i) h_in[i] = 0.25f * (i + 1);
    float *d_in = nullptr, *d_out = nullptr;
    musaMalloc(&d_in, sizeof(h_in)); musaMalloc(&d_out, sizeof(h_out));
    musaMemcpy(d_in, h_in, sizeof(h_in), musaMemcpyHostToDevice);
    heavy_spill_k<<<1, 32>>>(d_in, d_out, 64);
    musaError_t e = musaDeviceSynchronize();
    musaMemcpy(h_out, d_out, sizeof(h_out), musaMemcpyDeviceToHost);
    printf("rc=%d out=%.3f,%.3f\n", (int)e, h_out[0], h_out[1]);
    musaFree(d_in); musaFree(d_out);
    return (int)e;
}
"""


@register_probe("micro_mcc_reg240_spill")
def probe_mcc_reg240_spill(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    t0 = time.monotonic()
    kb_id = str(entry.get("id", "S5000-MCC-003"))
    mcc = _find_mcc()
    if not mcc or not _has_gpu():
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_SKIPPED, (time.monotonic() - t0) * 1000.0, "mcc or MTT S5000 GPU unavailable.")

    flags = _extra_build_flags()
    with tempfile.TemporaryDirectory(prefix="cngpu-reg240-") as td:
        mu_path = Path(td) / "repro.mu"
        obj_path = Path(td) / "repro.mp31.mubin"
        mu_path.write_text(_MU_REG240_SPILL, encoding="utf-8")
        # 1. Inspect device ELF metadata for temp_regs / attr_regs / private_memory_size
        rc_d, _, err_d, to_d, _ = _run_timed(
            [mcc, "--offload-arch=mp_31", "--musa-device-only", "-O3", *flags, "-c", str(mu_path), "-o", str(obj_path)],
            min(12.0, timeout_s),
        )
        max_regs, max_attr, max_priv = 0, 0, 0
        if rc_d == 0 and not to_d and obj_path.is_file():
            raw = obj_path.read_bytes()
            slices, _ = extract_offload_device_elfs(raw)
            elfs = [b for _, b in slices] if slices else [raw]
            for elf in elfs:
                for k in parse_mtgpu_note_metadata(elf):
                    if "heavy_spill_k" in str(k.get(".name", "")):
                        max_regs = max(max_regs, int(k.get(".temp_reg_count", 0) or 0))
                        max_attr = max(max_attr, int(k.get(".attr_reg_count", 0) or 0))
                        max_priv = max(max_priv, int(k.get(".private_memory_size", 0) or 0))
        # 2. Execute on GPU
        res, _ = _compile_and_run_mu(_MU_REG240_SPILL, extra_flags=flags, compile_timeout=min(12.0, timeout_s), run_timeout=8.0)
    elapsed = (time.monotonic() - t0) * 1000.0
    ev = {"temp_regs": max_regs, "attr_regs": max_attr, "private_mem_bytes": max_priv, "flags": flags, **res}
    if res.get("stage") != "run":
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_INCONCLUSIVE, elapsed, f"Compile failed: {res.get('stderr', '')}", ev)
    if res.get("rc") != 0 or res.get("timed_out"):
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_PRESENT, elapsed, f"High-spill kernel faulted on GPU (rc={res.get('rc')}, regs={max_regs}, priv={max_priv}B).", ev)
    if max_regs >= 240 and max_priv > 0:
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_PRESENT, elapsed, f"Kernel hit mp_31 danger zone: temp_regs={max_regs} (attr={max_attr}), priv={max_priv}B.", ev)
    return ProbeResult(kb_id, "mcc", "micro", VERDICT_ABSENT, elapsed, f"Kernel clean: temp_regs={max_regs}, attr={max_attr}, priv={max_priv}B, rc=0.", ev)


_MU_EARLY_INLINE_SROA = r"""
#include <musa_runtime.h>
struct VecBox { float v[16]; };
__device__ void leaf_op(VecBox* a, const VecBox* b, int k) {
    for (int i = 0; i < 16; ++i) a->v[i] = a->v[i] * 0.95f + b->v[(i + k) & 15] * 0.05f;
}
__device__ void mid_op(VecBox* a, int k) {
    VecBox tmp;
    for (int i = 0; i < 16; ++i) tmp.v[i] = a->v[(i + 3) & 15] + 0.1f * k;
    leaf_op(a, &tmp, k);
    leaf_op(&tmp, a, k + 1);
    leaf_op(a, &tmp, k + 2);
}
__device__ void top_op(VecBox* a, int k) {
    VecBox t1 = *a, t2 = *a;
    mid_op(&t1, k);
    mid_op(&t2, k + 3);
    leaf_op(&t1, &t2, k + 5);
    *a = t1;
}
__global__ void sroa_stress_k(float* out, int n) {
    int i = threadIdx.x;
    VecBox b;
    for (int j = 0; j < 16; ++j) b.v[j] = (float)(i + j);
    top_op(&b, 1);
    top_op(&b, 2);
    top_op(&b, 3);
    if (i < n) out[i] = b.v[0] + b.v[15];
}
"""


@register_probe("micro_mcc_early_inline_sroa")
def probe_mcc_early_inline_sroa(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    t0 = time.monotonic()
    kb_id = str(entry.get("id", "S5000-MCC-004"))
    mcc = _find_mcc()
    if not mcc:
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_SKIPPED, (time.monotonic() - t0) * 1000.0, "mcc compiler unavailable.")

    extra = _extra_build_flags()
    with tempfile.TemporaryDirectory(prefix="cngpu-sroa-") as td:
        mu_path = Path(td) / "sroa.mu"
        out_def = Path(td) / "def.o"
        out_fix = Path(td) / "fix.o"
        mu_path.write_text(_MU_EARLY_INLINE_SROA, encoding="utf-8")

        base_cmd = [mcc, "--offload-arch=mp_31", "--musa-device-only", "-O3", "-c", str(mu_path)]
        rc1, _, err1, to1, ms1 = _run_timed([*base_cmd, *extra, "-o", str(out_def)], min(15.0, timeout_s * 0.65))
        fix_flags = ["-mllvm", "-mtgpu-early-inline-all=false", "-mllvm", "-simplifycfg-hoist-common=false", "-mllvm", "-mtgpu-max-attr-reg=8"]
        rc2, _, err2, to2, ms2 = _run_timed([*base_cmd, *fix_flags, "-o", str(out_fix)], min(10.0, timeout_s * 0.35))

    elapsed = (time.monotonic() - t0) * 1000.0
    ratio = round(ms1 / max(ms2, 1.0), 2)
    ev = {"default_ms": round(ms1, 1), "no_early_inline_ms": round(ms2, 1), "ratio": ratio, "default_timed_out": to1, "flags": extra}
    if to2 or rc2 != 0:
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_INCONCLUSIVE, elapsed, f"Reference -mtgpu-early-inline-all=false compile failed: {err2[-200:]}", ev)
    if to1:
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_PRESENT, elapsed, f"Default mcc compile hung/timed out (>{ms1:.0f}ms) while -mtgpu-early-inline-all=false finished in {ms2:.0f}ms.", ev)
    if rc1 != 0:
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_INCONCLUSIVE, elapsed, f"Default mcc compile errored: {err1[-200:]}", ev)
    if ms1 >= 1500.0 and ratio >= 3.0:
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_PRESENT, elapsed, f"mtgpu-early-inline-all compile blowup: {ms1:.0f}ms vs {ms2:.0f}ms ({ratio}x).", ev)
    return ProbeResult(kb_id, "mcc", "micro", VERDICT_ABSENT, elapsed, f"Compile time balanced: {ms1:.0f}ms vs {ms2:.0f}ms ({ratio}x).", ev)


_MU_SIMPLIFYCFG_ACTIVEMASK = r"""
#include <cstdio>
#include <musa_runtime.h>
__global__ void activemask_hoist_k(unsigned int* out) {
    int tid = threadIdx.x;
    unsigned int m = 0;
    if (tid < 16) {
        m = __activemask();
        out[tid] = m;
    } else {
        m = __activemask();
        out[tid] = m;
    }
}
int main() {
    unsigned int h_out[32] = {0};
    unsigned int* d_out = nullptr;
    musaMalloc(&d_out, sizeof(h_out));
    musaMemset(d_out, 0, sizeof(h_out));
    activemask_hoist_k<<<1, 32>>>(d_out);
    musaError_t e = musaDeviceSynchronize();
    musaMemcpy(h_out, d_out, sizeof(h_out), musaMemcpyDeviceToHost);
    printf("rc=%d lo=0x%08x hi=0x%08x\n", (int)e, h_out[0], h_out[16]);
    musaFree(d_out);
    return (int)e;
}
"""


@register_probe("micro_mcc_simplifycfg_activemask")
def probe_mcc_simplifycfg_activemask(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    t0 = time.monotonic()
    kb_id = str(entry.get("id", "S5000-MCC-006"))
    if not _find_mcc() or not _has_gpu():
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_SKIPPED, (time.monotonic() - t0) * 1000.0, "mcc or MTT S5000 GPU unavailable.")

    flags = _extra_build_flags()
    res, err_tag = _compile_and_run_mu(_MU_SIMPLIFYCFG_ACTIVEMASK, extra_flags=flags, compile_timeout=min(12.0, timeout_s), run_timeout=8.0)
    elapsed = (time.monotonic() - t0) * 1000.0
    if err_tag or res.get("stage") != "run":
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_INCONCLUSIVE, elapsed, f"Compile failed: {res.get('stderr', err_tag)}", res)
    if res.get("timed_out"):
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_PRESENT, elapsed, "Divergent __activemask() kernel hung on GPU.", {**res, "flags": flags})
    stdout = res.get("stdout", "")
    expected = "rc=0 lo=0x0000ffff hi=0xffff0000"
    if expected in stdout:
        return ProbeResult(kb_id, "mcc", "micro", VERDICT_ABSENT, elapsed, f"Divergent __activemask() preserved split masks ({stdout}).", {**res, "flags": flags})
    return ProbeResult(kb_id, "mcc", "micro", VERDICT_PRESENT, elapsed, f"SimplifyCFG hoisted __activemask() above divergent branch: got `{stdout}`, expected `{expected}`.", {**res, "flags": flags})
