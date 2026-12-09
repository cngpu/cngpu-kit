"""Minimal MUSA runtime micro-reproducers (IPC offset, VMM dirty pages, USERQ, Warp mempool)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from ..commands.run import _terminate_process_group
from .base import (
    VERDICT_ABSENT,
    VERDICT_INCONCLUSIVE,
    VERDICT_PRESENT,
    VERDICT_SKIPPED,
    ProbeResult,
    register_probe,
)


def _find_musa_cxx() -> tuple[str | None, Path, Path | None]:
    musa_home = Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    inc = musa_home / "include"
    if not (inc / "musa.h").is_file():
        return None, musa_home, None
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    lib_dir: Path | None = None
    for cand in (Path("/usr/lib/x86_64-linux-gnu"), musa_home / "lib"):
        if (cand / "libmusa.so").exists():
            lib_dir = cand
            break
    return cxx, musa_home, lib_dir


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


def _run_timed(cmd: list[str], timeout_s: float, env: dict[str, str] | None = None) -> tuple[int, str, str, bool, float]:
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        env=env,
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


_CPP_IPC_SUBSLICE = r"""
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <musa.h>

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return 0;
}

int main(int argc, char** argv) {
    if (muInit(0) != MUSA_SUCCESS) { printf("err=muInit\n"); return 2; }
    MUdevice dev = 0; MUcontext ctx = nullptr;
    if (muDeviceGet(&dev, 0) != MUSA_SUCCESS || muDevicePrimaryCtxRetain(&ctx, dev) != MUSA_SUCCESS || muCtxSetCurrent(ctx) != MUSA_SUCCESS) {
        printf("err=ctx\n"); return 2;
    }
    if (argc == 3 && strcmp(argv[1], "--child") == 0) {
        MUipcMemHandle h{};
        const char* s = argv[2];
        unsigned char* p = reinterpret_cast<unsigned char*>(&h);
        for (size_t i = 0; i < sizeof(h); ++i) p[i] = (unsigned char)((hexval(s[2*i]) << 4) | hexval(s[2*i+1]));
        MUdeviceptr ptr = 0;
        MUresult r = muIpcOpenMemHandle(&ptr, h, MU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS);
        if (r != MUSA_SUCCESS) { printf("err=open_%d\n", (int)r); return 3; }
        uint32_t val = 0;
        muMemcpyDtoH(&val, ptr, sizeof(val));
        muCtxSynchronize();
        printf("child_val=0x%08x\n", val);
        muIpcCloseMemHandle(ptr);
        return 0;
    }
    const size_t total = 2 * 1024 * 1024;
    const size_t offset = 1024 * 1024;
    MUdeviceptr base = 0;
    if (muMemAlloc(&base, total) != MUSA_SUCCESS) { printf("err=alloc\n"); return 2; }
    uint32_t v0 = 0x11111111u, v1 = 0x22222222u;
    muMemcpyHtoD(base, &v0, sizeof(v0));
    muMemcpyHtoD(base + offset, &v1, sizeof(v1));
    muCtxSynchronize();
    MUipcMemHandle h{};
    MUresult hr = muIpcGetMemHandle(&h, base + offset);
    if (hr != MUSA_SUCCESS) { printf("err=gethandle_%d\n", (int)hr); muMemFree(base); return 3; }
    char hex[sizeof(h)*2 + 1];
    const unsigned char* p = reinterpret_cast<const unsigned char*>(&h);
    for (size_t i = 0; i < sizeof(h); ++i) sprintf(hex + 2*i, "%02x", p[i]);
    hex[sizeof(h)*2] = '\0';
    printf("handle=%s\n", hex);
    fflush(stdout);
    char buf[16];
    if (fgets(buf, sizeof(buf), stdin) == nullptr) {}
    muMemFree(base);
    return 0;
}
"""


@register_probe("micro_ipc_subslice_offset")
def probe_ipc_subslice_offset(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    t0 = time.monotonic()
    kb_id = str(entry.get("id", "S5000-LLM-004"))
    cxx, musa_home, lib_dir = _find_musa_cxx()
    if not cxx or not lib_dir or not _has_gpu():
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_SKIPPED, (time.monotonic() - t0) * 1000.0, "g++/musa.h/libmusa.so or GPU unavailable.")

    with tempfile.TemporaryDirectory(prefix="cngpu-ipc-") as td:
        src = Path(td) / "ipc.cpp"
        exe = Path(td) / "ipc"
        src.write_text(_CPP_IPC_SUBSLICE, encoding="utf-8")
        rc, _, err, to, _ = _run_timed(
            [cxx, "-O2", str(src), f"-I{musa_home / 'include'}", f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}", "-lmusa", "-o", str(exe)],
            min(10.0, timeout_s),
        )
        if to or rc != 0:
            return ProbeResult(kb_id, "runtime", "micro", VERDICT_INCONCLUSIVE, (time.monotonic() - t0) * 1000.0, f"IPC helper compile failed: {err[-200:]}")

        parent = subprocess.Popen(
            [str(exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            assert parent.stdout is not None and parent.stdin is not None
            first_line = parent.stdout.readline().strip()
            if not first_line.startswith("handle="):
                return ProbeResult(kb_id, "runtime", "micro", VERDICT_INCONCLUSIVE, (time.monotonic() - t0) * 1000.0, f"IPC parent did not emit handle: `{first_line}`")
            handle_hex = first_line.split("=", 1)[1]
            crc, cout, cerr, cto, _ = _run_timed([str(exe), "--child", handle_hex], min(10.0, timeout_s))
            try:
                parent.stdin.write("done\n")
                parent.stdin.flush()
            except OSError:
                pass
        finally:
            _terminate_process_group(parent, grace_s=2.0)

    elapsed = (time.monotonic() - t0) * 1000.0
    ev = {"child_rc": crc, "child_stdout": cout.strip(), "child_stderr": cerr.strip()[-200:]}
    if cto or crc != 0:
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_INCONCLUSIVE, elapsed, f"IPC child failed (rc={crc}): `{cout.strip()}`", ev)
    if "child_val=0x11111111" in cout:
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_PRESENT, elapsed, "muIpcGetMemHandle on base+1MiB reopened at base+0 (read 0x11111111 instead of 0x22222222).", ev)
    if "child_val=0x22222222" in cout:
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_ABSENT, elapsed, "muIpcGetMemHandle preserved +1MiB sub-slice offset (read 0x22222222).", ev)
    return ProbeResult(kb_id, "runtime", "micro", VERDICT_INCONCLUSIVE, elapsed, f"Unexpected child output: `{cout.strip()}`", ev)


_CPP_VMM_DIRTY = r"""
#include <cstdio>
#include <cstdint>
#include <musa.h>

int main() {
    if (muInit(0) != MUSA_SUCCESS) { printf("err=muInit\n"); return 2; }
    MUdevice dev = 0; MUcontext ctx = nullptr;
    if (muDeviceGet(&dev, 0) != MUSA_SUCCESS || muDevicePrimaryCtxRetain(&ctx, dev) != MUSA_SUCCESS || muCtxSetCurrent(ctx) != MUSA_SUCCESS) {
        printf("err=ctx\n"); return 2;
    }
    int vmm = 0;
    if (muDeviceGetAttribute(&vmm, MU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev) != MUSA_SUCCESS || vmm != 1) {
        printf("skip=no_vmm\n"); return 0;
    }
    MUmemAllocationProp prop{};
    prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t gran = 0;
    if (muMemGetAllocationGranularity(&gran, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM) != MUSA_SUCCESS || gran == 0) {
        printf("err=gran\n"); return 2;
    }
    MUdeviceptr va = 0;
    if (muMemAddressReserve(&va, gran, gran, 0, 0) != MUSA_SUCCESS) { printf("err=reserve\n"); return 2; }
    MUmemAccessDesc acc{};
    acc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id = dev;
    acc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    MUmemGenericAllocationHandle h1{};
    if (muMemCreate(&h1, gran, &prop, 0) != MUSA_SUCCESS) { printf("err=create1\n"); return 2; }
    muMemMap(va, gran, 0, h1, 0);
    muMemSetAccess(va, gran, &acc, 1);
    muMemsetD32(va, 0xDEADBEEFu, gran / 4);
    muCtxSynchronize();
    muMemUnmap(va, gran);
    muMemRelease(h1);

    uint32_t sample[1024];
    int dirty_words = 0, sentinel_hits = 0;
    for (int iter = 0; iter < 4 && dirty_words == 0; ++iter) {
        MUmemGenericAllocationHandle h2{};
        if (muMemCreate(&h2, gran, &prop, 0) != MUSA_SUCCESS) { printf("err=create2\n"); return 2; }
        muMemMap(va, gran, 0, h2, 0);
        muMemSetAccess(va, gran, &acc, 1);
        muMemcpyDtoH(sample, va, sizeof(sample));
        muCtxSynchronize();
        for (int i = 0; i < 1024; ++i) {
            if (sample[i] != 0) ++dirty_words;
            if (sample[i] == 0xDEADBEEFu) ++sentinel_hits;
        }
        muMemUnmap(va, gran);
        muMemRelease(h2);
    }
    muMemAddressFree(va, gran);
    printf("gran=%zu dirty=%d sentinel=%d\n", gran, dirty_words, sentinel_hits);
    return 0;
}
"""


@register_probe("micro_vmm_dirty_pages")
def probe_vmm_dirty_pages(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    t0 = time.monotonic()
    kb_id = str(entry.get("id", "S5000-LLM-005"))
    cxx, musa_home, lib_dir = _find_musa_cxx()
    if not cxx or not lib_dir or not _has_gpu():
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_SKIPPED, (time.monotonic() - t0) * 1000.0, "g++/musa.h/libmusa.so or GPU unavailable.")

    with tempfile.TemporaryDirectory(prefix="cngpu-vmm-") as td:
        src = Path(td) / "vmm.cpp"
        exe = Path(td) / "vmm"
        src.write_text(_CPP_VMM_DIRTY, encoding="utf-8")
        rc, _, err, to, _ = _run_timed(
            [cxx, "-O2", str(src), f"-I{musa_home / 'include'}", f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}", "-lmusa", "-o", str(exe)],
            min(10.0, timeout_s),
        )
        if to or rc != 0:
            return ProbeResult(kb_id, "runtime", "micro", VERDICT_INCONCLUSIVE, (time.monotonic() - t0) * 1000.0, f"VMM helper compile failed: {err[-200:]}")
        rrc, out, rerr, rto, _ = _run_timed([str(exe)], min(10.0, timeout_s))

    elapsed = (time.monotonic() - t0) * 1000.0
    out_s = out.strip()
    ev = {"rc": rrc, "stdout": out_s, "stderr": rerr.strip()[-200:]}
    if "skip=no_vmm" in out_s:
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_SKIPPED, elapsed, "Driver reports VMM unsupported.", ev)
    if rto or rrc != 0 or "dirty=" not in out_s:
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_INCONCLUSIVE, elapsed, f"VMM probe failed (rc={rrc}): `{out_s}`", ev)
    dirty = int(out_s.split("dirty=", 1)[1].split()[0])
    if dirty > 0:
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_PRESENT, elapsed, f"Recycled muMemCreate page contained non-zero dirty data ({out_s}).", ev)
    return ProbeResult(kb_id, "runtime", "micro", VERDICT_ABSENT, elapsed, f"Fresh muMemCreate pages read strictly zero ({out_s}).", ev)


_PY_USERQ_NONZERO = r"""
import torch, torch_musa
streams = [torch.musa.Stream() for _ in range(4)]
xs = [(torch.arange(4096, device="musa") % (i + 3) == 0) for i in range(4)]
for _ in range(60):
    for s, x in zip(streams, xs):
        with torch.musa.stream(s):
            _ = torch.nonzero(x)
torch.musa.synchronize()
print("USERQ_OK")
"""


@register_probe("micro_userq_multistream_nonzero")
def probe_userq_multistream_nonzero(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    t0 = time.monotonic()
    kb_id = str(entry.get("id", "S5000-COMM-003"))
    if not _has_gpu() or importlib.util.find_spec("torch") is None or importlib.util.find_spec("torch_musa") is None:
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_SKIPPED, (time.monotonic() - t0) * 1000.0, "torch/torch_musa or GPU unavailable in current Python.")

    env = os.environ.copy()
    userq_val = env.get("MUSA_USERQ", "1")
    env["MUSA_USERQ"] = userq_val
    rc, out, err, timed_out, _ = _run_timed([sys.executable, "-c", _PY_USERQ_NONZERO], min(12.0, timeout_s), env=env)
    elapsed = (time.monotonic() - t0) * 1000.0
    ev = {"MUSA_USERQ": userq_val, "rc": rc, "timed_out": timed_out, "stderr_tail": err.strip()[-200:]}
    if timed_out:
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_PRESENT, elapsed, f"4-stream torch.nonzero hung under MUSA_USERQ={userq_val} (>12s).", ev)
    if rc == 0 and "USERQ_OK" in out:
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_ABSENT, elapsed, f"4-stream torch.nonzero completed cleanly under MUSA_USERQ={userq_val} ({elapsed:.0f}ms).", ev)
    return ProbeResult(kb_id, "runtime", "micro", VERDICT_INCONCLUSIVE, elapsed, f"Probe exited rc={rc}: {err.strip()[-160:]}", ev)


_PY_WARP_MEMPOOL = r"""
import os, warp as wp
disable = os.environ.get("WARP_MUSA_DISABLE_MEMPOOL") == "1"
if disable:
    wp.config.enable_mempools_at_init = False
wp.init()
def rss_mb():
    for ln in open("/proc/self/status"):
        if ln.startswith("VmRSS:"):
            return int(ln.split()[1]) / 1024.0
    return 0.0
r0 = 0.0
for i in range(55):
    arr = wp.empty(4_000_000, dtype=wp.float32, device="cuda:0")
    arr.zero_()
    wp.synchronize()
    del arr
    if i == 5:
        r0 = rss_mb()
r1 = rss_mb()
print(f"disable={int(disable)} rss0={r0:.1f} rss1={r1:.1f} delta={r1-r0:.1f}")
"""


@register_probe("micro_warp_mempool_growth")
def probe_warp_mempool_growth(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    t0 = time.monotonic()
    kb_id = str(entry.get("id", "S5000-SIM-001"))
    if not _has_gpu() or importlib.util.find_spec("warp") is None:
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_SKIPPED, (time.monotonic() - t0) * 1000.0, "warp or GPU unavailable in current Python.")

    rc, out, err, timed_out, _ = _run_timed([sys.executable, "-c", _PY_WARP_MEMPOOL], min(22.0, timeout_s))
    elapsed = (time.monotonic() - t0) * 1000.0
    out_s = out.strip()
    ev = {"rc": rc, "stdout": out_s, "timed_out": timed_out, "stderr_tail": err.strip()[-200:]}
    if timed_out or rc != 0 or "delta=" not in out_s:
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_INCONCLUSIVE, elapsed, f"Warp mempool probe failed (rc={rc}): {err.strip()[-160:]}", ev)
    delta = float(out_s.split("delta=", 1)[1].split()[0])
    ev["rss_delta_mb"] = delta
    if delta > 120.0:
        return ProbeResult(kb_id, "runtime", "micro", VERDICT_PRESENT, elapsed, f"Warp MUSA mempool host RSS grew +{delta:.1f} MiB over 50 alloc cycles ({out_s}).", ev)
    return ProbeResult(kb_id, "runtime", "micro", VERDICT_ABSENT, elapsed, f"Warp MUSA RSS stayed flat ({delta:+.1f} MiB over 50 alloc cycles; {out_s}).", ev)
