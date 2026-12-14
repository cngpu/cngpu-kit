"""Isolated PyTorch measurements for cngpu roofline. Only main imports torch."""
from __future__ import annotations

import argparse
from contextlib import suppress
import importlib
import json
import math
import time

from ..schema import EXIT_ENV_FAIL, EXIT_ERROR

MIB = 1024**2
DEVICES = ("musa", "npu", "mlu", "cuda")
SIZES = (1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512)
SHAPES = ((512, 4096, 4096), (2048, 4096, 4096), (4096, 4096, 4096), (512, 7168, 7168))


def _reason(exc: Exception) -> str:
    message = str(exc).strip().partition("\n")[0][:160]
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


class Accelerator:
    def __init__(self, torch, kind: str):
        self.torch = torch
        self.kind = kind
        self.api = getattr(torch, kind)

    @classmethod
    def detect(cls, torch, requested: str) -> Accelerator:
        errors = []
        for kind in DEVICES if requested == "auto" else (requested,):
            try:
                if kind != "cuda":
                    importlib.import_module(f"torch_{kind}")
                device = cls(torch, kind)
                if device.api.is_available():
                    return device
                errors.append(f"{kind}: unavailable")
            except Exception as exc:
                errors.append(f"{kind}: {_reason(exc)}")
        raise RuntimeError("No available accelerator (" + ", ".join(errors) + ")")

    def set_device(self, gpu: int) -> None:
        if gpu < 0:
            raise ValueError("GPU index must be non-negative")
        self.api.set_device(gpu)
        self.target = f"{self.kind}:{gpu}"
        # Force lazy initialization before treating any failed feature as optional.
        self.torch.empty(1, device=self.target)
        self.synchronize()

    def synchronize(self) -> None:
        self.api.synchronize()

    def empty_cache(self) -> None:
        with suppress(Exception):
            self.api.empty_cache()

    def mem_get_info(self, gpu: int) -> tuple[int | None, int | None]:
        try:
            try:
                free, total = self.api.mem_get_info(gpu)
            except TypeError:
                free, total = self.api.mem_get_info()
            # PPU can return free > total. Keep capacity, discard invalid free.
            return (free if 0 <= free <= total else None, total if total > 0 else None)
        except Exception:
            return None, None

    def get_device_properties(self, gpu: int) -> dict:
        props = None
        with suppress(Exception):
            props = self.api.get_device_properties(gpu)
        name = getattr(props, "name", None)
        if not name:
            with suppress(Exception):
                name = self.api.get_device_name(gpu)
        arch = getattr(props, "gcnArchName", None)
        if (not arch or arch == name) and hasattr(props, "major") and hasattr(props, "minor"):
            arch = f"{props.major}.{props.minor}"
        l2 = getattr(props, "L2_cache_size", None) or getattr(props, "l2_cache_size", None)
        free, total = self.mem_get_info(gpu)
        total = getattr(props, "total_memory", None) or total
        return {
            "name": name, "backend_type": self.kind, "device_index": gpu, "arch": arch,
            "multiprocessors": getattr(props, "multi_processor_count", None),
            "reported_l2_mb": l2 / MIB if l2 else None,
            "vram_gib": total / 1024**3 if total else None,
            "free_gib": free / 1024**3 if free is not None and total and free <= total else None,
            "torch_version": str(self.torch.__version__),
        }

    def make_event(self):
        return self.api.Event(enable_timing=True)

    def measure(self, fn, warmup: int, iters: int, *, events: bool = True) -> dict:
        """Measure one batch. Keep a synchronized wall time even for broken event APIs."""
        for _ in range(warmup):
            fn()
        self.synchronize()
        if events:
            try:
                start, end = self.make_event(), self.make_event()
                start.record()
            except Exception:
                events = False
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        if events:
            try:
                end.record()
            except Exception:
                events = False
        self.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        timer = "wall"
        if events:
            with suppress(Exception):
                elapsed = start.elapsed_time(end)
                if math.isfinite(elapsed) and elapsed > 0:
                    ms, timer = elapsed, "event"
        if ms <= 0:
            raise RuntimeError("Timer did not advance")
        return {"ms": ms / iters, "timer": timer, "iters": iters}

    def try_graph_capture(self, x, count: int) -> dict:
        try:
            graph_cls = getattr(self.api, "MUSAGraph", None) or getattr(self.api, "CUDAGraph", None)
            if graph_cls is None:
                raise RuntimeError(f"No graph API on torch.{self.kind}")
            graph = graph_cls()
            stream = self.api.Stream()
            stream.wait_stream(self.api.current_stream())
            with self.api.stream(stream):
                for _ in range(3):
                    x.add_(1.0)
            self.api.current_stream().wait_stream(stream)
            with self.api.graph(graph):
                for _ in range(count):
                    x.add_(1.0)
            before = x.item()
            timing = self.measure(graph.replay, 0, 20, events=False)
            if x.item() - before != count * 20:
                raise RuntimeError("Graph replay did not execute the captured additions")
            return {"graph_status": "ok", "graph_us_per_op": timing["ms"] * 1000 / count}
        except Exception as exc:
            return {"graph_status": "unsupported", "graph_reason": _reason(exc)}


def memory_sweep(dev: Accelerator, props: dict, quick: bool) -> list[dict]:
    torch = dev.torch
    rows = []
    for mb in (4, 16, 32, 64, 256) if quick else SIZES:
        if props["vram_gib"] and mb > props["vram_gib"] * 1024 * 0.2:
            continue
        row = {"tensor_mb": mb, "rw_mb": 2 * mb}
        numel = mb * MIB // 4
        a = b = None
        try:
            b = torch.ones(numel, dtype=torch.float32, device=dev.target)
            a = torch.empty_like(b)
            iters = (8 if quick else 12) if mb >= 256 else (15 if quick else 30)
            timing = dev.measure(lambda: torch.add(b, 1.0, out=a), 5 if quick else 8, iters)
            row.update(timing, status="ok", bw_gbs=2 * numel * 4 / (timing["ms"] * 1e6))
        except Exception as exc:
            row.update(status="unsupported", reason=_reason(exc))
        finally:
            del a, b
        rows.append(row)
    dev.empty_cache()
    return rows


def _fp8_op(dev: Accelerator, op: str, m: int, n: int, k: int):
    torch = dev.torch
    blockwise = op == "deep_gemm.fp8_gemm_nt"
    if blockwise:
        import deep_gemm
        gemm = deep_gemm.fp8_gemm_nt
    else:
        gemm = torch._scaled_mm
    dtype = torch.float8_e4m3fn
    source_dtype = torch.bfloat16 if blockwise else torch.float16
    a = torch.randn(m, k, device=dev.target, dtype=source_dtype).to(dtype)
    # Contiguous [N,K] for NT, column-major [K,N] for _scaled_mm.
    bt = torch.randn(n, k, device=dev.target, dtype=source_dtype).to(dtype)
    if blockwise:
        sa = torch.ones((m, k // 128), device=dev.target, dtype=torch.float32)
        sa = deep_gemm.get_mn_major_tma_aligned_tensor(sa)
        sb = torch.ones((n // 128, k // 128), device=dev.target, dtype=torch.float32)
        out = torch.empty((m, n), device=dev.target, dtype=torch.bfloat16)

        def step():
            gemm((a, sa), (bt, sb), out)
            return out

        return step

    b = bt.t()
    scale = torch.ones(1, device=dev.target, dtype=torch.float32)
    return lambda: gemm(a, b, scale_a=scale, scale_b=scale, out_dtype=torch.float16)


def _gemm(dev: Accelerator, dtype: str, op: str, shape: tuple, quick: bool) -> dict:
    torch = dev.torch
    m, n, k = shape
    if dtype == "fp8":
        step = _fp8_op(dev, op, m, n, k)
    elif dtype == "int8":
        gemm = torch._int_mm
        a = torch.randint(-8, 8, (m, k), device=dev.target, dtype=torch.int8)
        # Column-major [K, N] (w_nk.t()) is required for cuBLASLt/HGBLAS INT8 Tensor Core IMMA fast paths.
        b = torch.randint(-8, 8, (n, k), device=dev.target, dtype=torch.int8).t()
        step = lambda: gemm(a, b)
    else:
        dt = getattr(torch, {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}[dtype])
        a = torch.randn(m, k, device=dev.target, dtype=dt).mul_(0.02)
        b = torch.randn(k, n, device=dev.target, dtype=dt).mul_(0.02)
        step = lambda: torch.matmul(a, b)

    # Reuse the first warmup for parity and limit repetitions on slow fallback kernels.
    dev.synchronize()
    start = time.perf_counter()
    out = step()
    dev.synchronize()
    slow = time.perf_counter() - start > 0.05
    if isinstance(out, tuple):  # Older _scaled_mm returns (output, amax).
        out = out[0]
    if dtype == "int8" and out.dtype != torch.int32:
        raise RuntimeError("_int_mm did not return int32")
    sample = out[:8, :8].cpu().float()
    finite = bool(torch.isfinite(sample).all().item())
    result = {"finite": finite}
    if not finite:
        return {**result, "status": "invalid", "reason": "Non-finite GEMM sample"}
    if op == "torch.matmul":
        ref = torch.matmul(a[:8].cpu().float(), b[:, :8].cpu().float())
        error = (sample - ref).abs().max().item()
        if not math.isfinite(error):
            return {**result, "status": "invalid", "reason": "Non-finite FP32 comparison"}
        result["max_abs_err"] = error
    del out
    iters = 10 if quick else 20
    timing = dev.measure(step, 0 if slow else 4, iters // 5 if slow else iters)
    key = "tops" if dtype == "int8" else "tflops"
    rate = 2 * m * n * k / (timing["ms"] * 1e9)
    return {**result, **timing, "status": "ok", key: rate}


def compute_sweep(dev: Accelerator, quick: bool) -> dict:
    shapes = (SHAPES[0], SHAPES[2]) if quick else SHAPES
    ops = {
        "fp32": ("torch.matmul",), "fp16": ("torch.matmul",), "bf16": ("torch.matmul",),
        "int8": ("torch._int_mm",), "fp8": ("deep_gemm.fp8_gemm_nt", "torch._scaled_mm"),
    }
    compute = {}
    for dtype, candidates in ops.items():
        rows = []
        for op in candidates:
            for shape in shapes:
                try:
                    row = _gemm(dev, dtype, op, shape, quick)
                except Exception as exc:
                    row = {"status": "unsupported", "reason": _reason(exc)}
                rows.append({"shape_mnk": shape, "backend_op": op, **row})
        unit = "tops" if dtype == "int8" else "tflops"
        valid = [row for row in rows if row["status"] == "ok"]
        if valid:
            peak = max(valid, key=lambda r: r[unit])
            compute[dtype] = {"status": "ok", "backend_op": peak["backend_op"],
                              f"peak_{unit}": peak[unit], "results": rows}
        else:
            reasons = {r["backend_op"]: r["reason"] for r in rows}
            status = "invalid" if any(r["status"] == "invalid" for r in rows) else "unsupported"
            compute[dtype] = {"status": status, "results": rows,
                              "reason": " / ".join(f"{op}: {msg}" for op, msg in reasons.items())}
        dev.empty_cache()
    return compute


def launch_overhead(dev: Accelerator, quick: bool) -> dict:
    try:
        x = dev.torch.zeros(1, device=dev.target, dtype=dev.torch.float32)
        timing = dev.measure(lambda: x.add_(1.0), 10, 400 if quick else 1000, events=False)
        eager = timing["ms"] * 1000
    except Exception as exc:
        return {"status": "unsupported", "reason": _reason(exc), "graph_status": "unsupported"}
    result = dev.try_graph_capture(x, 100 if quick else 200)
    if result["graph_status"] == "ok":
        result["launch_cliff_ratio"] = eager / result["graph_us_per_op"]
    return {"status": "ok", "eager_us_per_op": eager, **result}


def pcie_bandwidth(dev: Accelerator, quick: bool) -> dict:
    torch = dev.torch
    mb = 64 if quick else 128
    result = {"tensor_mb": mb}
    for mode in ("pinned", "pageable"):
        pinned = mode == "pinned"
        try:
            host = torch.ones(mb * MIB // 4, dtype=torch.float32, device="cpu", pin_memory=pinned)
            if pinned and not host.is_pinned():
                raise RuntimeError("Host allocation is not pinned")
            gpu = torch.ones(host.shape, dtype=torch.float32, device=dev.target)
        except Exception as exc:
            result[mode] = {"status": "unsupported", "reason": _reason(exc)}
            continue
        for direction, dst, src in (("h2d", gpu, host), ("d2h", host, gpu)):
            key = f"{mode}_{direction}"
            try:
                timing = dev.measure(lambda: dst.copy_(src, non_blocking=pinned),
                                     2, 5 if quick else 10, events=False)
                result[f"{key}_gbs"] = mb * MIB / (timing["ms"] * 1e6)
            except Exception as exc:
                result[key] = {"status": "unsupported", "reason": _reason(exc)}
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", *DEVICES), default="auto")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    try:
        import torch
        dev = Accelerator.detect(torch, args.device)
        dev.set_device(args.gpu)
    except Exception as exc:
        print(json.dumps({"status": "fail", "error": f"PyTorch accelerator unavailable: {exc}"[:600]}))
        return EXIT_ENV_FAIL

    try:
        props = dev.get_device_properties(args.gpu)
        report = {
            "status": "ok", "device": props,
            "memory_sweep": memory_sweep(dev, props, args.quick),
            "compute": compute_sweep(dev, args.quick),
            "pcie": pcie_bandwidth(dev, args.quick),
            "launch_overhead": launch_overhead(dev, args.quick),
        }
        print(json.dumps(report, allow_nan=False))
    except Exception as exc:
        print(json.dumps({"status": "fail", "error": _reason(exc)}))
        return EXIT_ERROR
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
