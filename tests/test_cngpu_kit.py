"""Unit tests for cngpu-kit CLI contract, leases, watchdog, ELF auditor, profiler, bench-ab, and KB."""
from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout

from cngpu_kit.backends.base import GPUInfo, HardwareBackend
from cngpu_kit.cli import main
from cngpu_kit.commands.bench_ab import run_bench_ab
from cngpu_kit.commands.inspect_elf import (
    ELF_MAGIC,
    MTGPU_NOTE_OWNER,
    MTGPU_NOTE_TYPE,
    SHT_NOTE,
    extract_cu_return_types,
    is_bool_type,
    is_device_elf,
    parse_mtgpu_note_metadata,
)
from cngpu_kit.commands.kb import load_catalog, load_errata, match_errata
from cngpu_kit.commands.profile import run_profile, summarize_trace_events
from cngpu_kit.commands.run import GPULease, run_command_leased
from cngpu_kit.schema import EXIT_ABI_HAZARD, EXIT_ENV_FAIL, EXIT_OK, EXIT_TIMEOUT, SCHEMA_VERSION


class _FakeBackend(HardwareBackend):
    name = "fake_s5000"
    vendor = "Moore Threads"
    arch = "mp_31"
    visible_devices_env = "MUSA_VISIBLE_DEVICES"

    def __init__(self, gpus: list[GPUInfo] | None = None) -> None:
        self._gpus = gpus if gpus is not None else [
            GPUInfo(0, "MTT S5000", 0, 81920, 0),
            GPUInfo(1, "MTT S5000", 4096, 81920, 45, compute_pids=(99999,)),
            GPUInfo(2, "MTT S5000", 0, 81920, 0),
        ]

    def is_present(self) -> bool:
        return True

    def list_gpus(self) -> list[GPUInfo]:
        return list(self._gpus)

    def hardware_invariants(self) -> dict:
        return {"arch": "mp_31", "l2_cache_mb": 60.0}

    def collect_doctor_facts(self, quick: bool = False):
        return {"gpus": {"count": len(self._gpus), "idle_indices": [g.index for g in self._gpus if g.is_idle]}}, [], []


def _encode_msgpack(obj) -> bytes:
    """Minimal encoder for test ELF MTGPU .note payloads."""
    if isinstance(obj, bool):
        return b"\xc3" if obj else b"\xc2"
    if isinstance(obj, int):
        if 0 <= obj <= 0x7F:
            return bytes([obj])
        return b"\xcd" + struct.pack(">H", obj)
    if isinstance(obj, str):
        raw = obj.encode("utf-8")
        if len(raw) < 32:
            return bytes([0xA0 | len(raw)]) + raw
        return b"\xd9" + bytes([len(raw)]) + raw
    if isinstance(obj, list):
        return bytes([0x90 | len(obj)]) + b"".join(_encode_msgpack(x) for x in obj)
    if isinstance(obj, dict):
        return bytes([0x80 | len(obj)]) + b"".join(_encode_msgpack(k) + _encode_msgpack(v) for k, v in obj.items())
    raise TypeError(type(obj))


def _make_synthetic_mtgpu_elf(kernels: list[dict], e_machine: int = 0x101) -> bytes:
    """Build a valid minimal 64-bit little-endian ELF containing an MTGPU .note section."""
    desc = _encode_msgpack({"mtgpu.kernels": kernels})
    owner = MTGPU_NOTE_OWNER.encode("ascii") + b"\x00"
    owner_pad = owner + b"\x00" * ((4 - (len(owner) % 4)) % 4)
    desc_pad = desc + b"\x00" * ((4 - (len(desc) % 4)) % 4)
    note_sec = struct.pack("<III", len(owner), len(desc), MTGPU_NOTE_TYPE) + owner_pad + desc_pad

    note_off = 64
    shoff = note_off + len(note_sec)
    # 64-byte ELF64 header
    ehdr = bytearray(64)
    ehdr[0:4] = ELF_MAGIC
    ehdr[4] = 2  # ELFCLASS64
    ehdr[5] = 1  # ELFDATA2LSB
    ehdr[6] = 1  # EV_CURRENT
    struct.pack_into("<H", ehdr, 18, e_machine)
    struct.pack_into("<Q", ehdr, 40, shoff)
    struct.pack_into("<HH", ehdr, 58, 64, 2)  # shentsize=64, shnum=2

    # Section 0: SHT_NULL, Section 1: SHT_NOTE
    sh0 = bytes(64)
    sh1 = bytearray(64)
    struct.pack_into("<I", sh1, 4, SHT_NOTE)
    struct.pack_into("<QQ", sh1, 24, note_off, len(note_sec))
    return bytes(ehdr) + note_sec + sh0 + bytes(sh1)


class TestKBAndCatalog(unittest.TestCase):
    def test_kb_covers_all_six_s5000_repos(self) -> None:
        entries = load_errata()
        self.assertGreaterEqual(len(entries), 20)
        repos = " ".join(e["source_repo"] for e in entries)
        for repo in ("s5000-infra", "s5000-sim-lab", "cycles_musa", "commx_musa", "deepinfer_musa", "specserve_musa"):
            self.assertIn(repo, repos)

    def test_kb_match_symptoms(self) -> None:
        m_ccd = match_errata("CUDA error 700 in ccd_kernel")
        self.assertTrue(any(e["id"] == "S5000-MCC-003" for e in m_ccd[:3]))

        m_flex = match_errata("collision_flex SROAPass compile hang")
        self.assertEqual(m_flex[0]["id"], "S5000-MCC-004")

        m_userq = match_errata("MUSA_USERQ=1 mudnnNonzero deadlock")
        self.assertEqual(m_userq[0]["id"], "S5000-COMM-003")

        m_tex = match_errata("cuTexObjectCreate 4K EXR pitch 65408")
        self.assertEqual(m_tex[0]["id"], "S5000-TEX-001")

    def test_catalog_contains_six_verified_projects(self) -> None:
        cat = load_catalog()
        names = {p["name"] for p in cat["projects"]}
        self.assertEqual(
            names,
            {"s5000-infra", "s5000-sim-lab", "cycles_musa", "commx_musa", "deepinfer_musa", "specserve_musa"},
        )


class TestCLIContract(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(argv)
        return rc, json.loads(buf.getvalue())

    def test_json_flag_before_or_after_subcommand(self) -> None:
        rc1, data1 = self._run_cli(["--json", "kb", "list"])
        rc2, data2 = self._run_cli(["kb", "list", "--json"])
        self.assertEqual(rc1, EXIT_OK)
        self.assertEqual(rc2, EXIT_OK)
        self.assertEqual(data1["schema_version"], SCHEMA_VERSION)
        self.assertEqual(data1["facts"]["count"], data2["facts"]["count"])

    def test_catalog_filter(self) -> None:
        rc, data = self._run_cli(["catalog", "--framework", "Warp", "--json"])
        self.assertEqual(rc, EXIT_OK)
        self.assertEqual([p["name"] for p in data["facts"]["projects"]], ["s5000-sim-lab"])

    def test_kb_show(self) -> None:
        rc, data = self._run_cli(["kb", "show", "S5000-SIM-001", "--json"])
        self.assertEqual(rc, EXIT_OK)
        self.assertIn("enable_mempools_at_init", data["facts"]["entry"]["fix"])


class TestRunAndLeases(unittest.TestCase):
    def test_gpu_lease_exclusion_and_release(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ldir = Path(td)
            l1 = GPULease(ldir)
            l2 = GPULease(ldir)
            got1 = l1.acquire([0, 2], count=1)
            self.assertEqual(got1, [0])
            got2 = l2.acquire([0, 2], count=1)
            self.assertEqual(got2, [2])
            with self.assertRaises(RuntimeError):
                GPULease(ldir).acquire([0], count=1, explicit=True)
            l1.release()
            l2.release()
            # After release, GPU 0 can be leased again
            with GPULease(ldir) as l3:
                self.assertEqual(l3.acquire([0], count=1, explicit=True), [0])

    def test_run_auto_leases_idle_gpu_and_reaps_timeout(self) -> None:
        backend = _FakeBackend()
        with tempfile.TemporaryDirectory() as td:
            resp = run_command_leased(
                backend,
                [sys.executable, "-c", "import os; print('VIS=' + os.environ.get('MUSA_VISIBLE_DEVICES', ''))"],
                num_gpus=1,
                lease_dir=Path(td),
                timeout_s=10.0,
            )
            self.assertEqual(resp.exit_code, EXIT_OK)
            self.assertEqual(resp.facts["leased_gpus"], [0])
            self.assertIn("VIS=0", resp.facts["stdout_tail"])

            # Busy GPU explicitly requested must fail with EXIT_ENV_FAIL
            resp_busy = run_command_leased(
                backend,
                [sys.executable, "-c", "print('nope')"],
                gpu_ids=[1],
                lease_dir=Path(td),
            )
            self.assertEqual(resp_busy.exit_code, EXIT_ENV_FAIL)

            # Timeout reaps entire process group with EXIT_TIMEOUT (124)
            resp_to = run_command_leased(
                backend,
                [sys.executable, "-c", "import time; time.sleep(30)"],
                timeout_s=0.6,
                sample_interval_s=0.2,
                lease_dir=Path(td),
            )
            self.assertEqual(resp_to.exit_code, EXIT_TIMEOUT)
            self.assertTrue(resp_to.facts["timed_out"])

            # Timeout with a child process holding stdout open must still reap & return promptly
            t0 = time.monotonic()
            resp_gc = run_command_leased(
                backend,
                [
                    sys.executable,
                    "-c",
                    "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])",
                ],
                timeout_s=0.4,
                sample_interval_s=0.2,
                lease_dir=Path(td),
            )
            dt = time.monotonic() - t0
            self.assertEqual(resp_gc.exit_code, EXIT_TIMEOUT)
            self.assertLess(dt, 7.5)

            # Empty GPU inventory must reject explicit GPU IDs
            empty_backend = _FakeBackend(gpus=[])
            resp_empty = run_command_leased(
                empty_backend,
                [sys.executable, "-c", "print('x')"],
                gpu_ids=[0],
                lease_dir=Path(td),
            )
            self.assertEqual(resp_empty.exit_code, EXIT_ENV_FAIL)

            # Missing executable returns clean error envelope
            resp_missing = run_command_leased(
                backend,
                ["/nonexistent_cngpu_binary_xyz"],
                lease_dir=Path(td),
            )
            self.assertEqual(resp_missing.exit_code, 1)

            # CLI rejects --gpu-ids="" and --gpus -1
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_empty_ids = main(["run", "--gpu-ids=", "--json", "--", sys.executable, "-c", "print(1)"])
            self.assertNotEqual(rc_empty_ids, EXIT_OK)
            self.assertEqual(json.loads(buf.getvalue())["status"], "fail")

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc_neg = main(["run", "--gpus", "-1", "--json", "--", sys.executable, "-c", "print(1)"])
            self.assertNotEqual(rc_neg, EXIT_OK)
            self.assertEqual(json.loads(buf2.getvalue())["status"], "fail")


class TestInspectElf(unittest.TestCase):
    def test_mtgpu_note_decoder_and_strict_hazard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            elf_path = Path(td) / "ccd_bad.mp31.fatbin"
            elf_bytes = _make_synthetic_mtgpu_elf([
                {
                    ".name": "ccd_kernel_forward",
                    ".temp_reg_count": 240,
                    ".attr_reg_count": 16,
                    ".private_memory_size": 1544,
                    ".shared_memory_size": 0,
                    ".call_flag": False,
                },
                {
                    ".name": "smem_bvh_good",
                    ".temp_reg_count": 97,
                    ".attr_reg_count": 8,
                    ".private_memory_size": 0,
                    ".shared_memory_size": 16396,
                    ".call_flag": False,
                },
            ])
            elf_path.write_bytes(elf_bytes)
            self.assertTrue(is_device_elf(elf_path))
            parsed = parse_mtgpu_note_metadata(elf_bytes)
            self.assertEqual(len(parsed), 2)

            # Host x86-64 ELF must be skipped by is_device_elf
            x86_path = Path(td) / "host.so"
            x86_path.write_bytes(_make_synthetic_mtgpu_elf([], e_machine=62))
            self.assertFalse(is_device_elf(x86_path))

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["inspect-elf", str(td), "--strict", "--json"])
            self.assertEqual(rc, EXIT_ABI_HAZARD)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["facts"]["binaries_scanned"], 1)
            self.assertEqual(data["facts"]["critical_hazards"], 1)
            self.assertEqual(data["anomalies"][0]["code"], "REG240_SPILL_FAULT")

    def test_cuda_callable_base_bool_return_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cu = Path(td) / "mod.cu"
            cu.write_text("static WP_NOINLINE CUDA_CALLABLE_BASE bool checkpositive_0(float x) { return x > 0; }\n")
            rmap = extract_cu_return_types(cu)
            self.assertTrue(is_bool_type(rmap.get("checkpositive_0")))

    def test_clang_offload_bundle_unbundling(self) -> None:
        device_elf = _make_synthetic_mtgpu_elf([
            {
                ".name": "saxpy_k",
                ".temp_reg_count": 32,
                ".attr_reg_count": 4,
                ".private_memory_size": 0,
                ".shared_memory_size": 0,
                ".call_flag": False,
            },
        ])
        t0 = b"host-x86_64-unknown-linux"
        t1 = b"musa-mtgpu-mt-musa--mp_31"
        header_len = 24 + 8 + (24 + len(t0)) + (24 + len(t1))
        off = 4096
        bundle = bytearray()
        bundle += b"__CLANG_OFFLOAD_BUNDLE__"
        bundle += struct.pack("<Q", 2)
        bundle += struct.pack("<QQQ", off, 0, len(t0)) + t0
        bundle += struct.pack("<QQQ", off, len(device_elf), len(t1)) + t1
        bundle += b"\x00" * (off - header_len)
        bundle += device_elf

        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "tiny.mp31.mubin"
            bp.write_bytes(bytes(bundle))
            self.assertTrue(is_device_elf(bp))
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["inspect-elf", str(bp), "--strict", "--json"])
            self.assertEqual(rc, EXIT_OK)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["facts"]["binaries_scanned"], 1)
            self.assertEqual(data["facts"]["kernels_total"], 1)
            self.assertEqual(data["facts"]["critical_hazards"], 0)
            self.assertEqual(data["facts"]["top_register_spill_kernels"][0]["name"], "saxpy_k")

            # Truncated offload bundle must NOT pass strict mode with exit 0
            trunc = Path(td) / "trunc.mp31.mubin"
            trunc.write_bytes(bytes(bundle[: off + 64]))
            self.assertFalse(is_device_elf(trunc))
            buf_t = io.StringIO()
            with redirect_stdout(buf_t):
                rc_t = main(["inspect-elf", str(trunc), "--strict", "--json"])
            self.assertNotEqual(rc_t, EXIT_OK)


class TestProfileAndBenchAB(unittest.TestCase):
    def test_profile_bottleneck_classifiers(self) -> None:
        events = []
        # 120 short eager kernel calls (<10 us) -> EAGER_LAUNCH_CLIFF
        for i in range(120):
            events.append({"cat": "musa_runtime", "name": "musaLaunchKernel", "args": {"correlation": i}})
            events.append({"cat": "kernel", "name": "tiny_elemwise", "dur": 4.0, "args": {"correlation": i}})
        # Unfused vllm silu+fp8 + separate rmsnorm + quant + p2p copy
        events.append({"cat": "kernel", "name": "vllm::silu_and_mul_per_block_quant", "dur": 5000.0})
        events.append({"cat": "kernel", "name": "rms_norm_kernel", "dur": 1200.0})
        events.append({"cat": "kernel", "name": "per_token_group_quant_fp8", "dur": 1500.0})
        events.append({"cat": "gpu_memcpy", "name": "Memcpy PtoP (Device -> Device)", "dur": 800.0})

        with tempfile.TemporaryDirectory() as td:
            tf = Path(td) / "trace.json"
            tf.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
            resp = run_profile(_FakeBackend(), trace_file=tf, top_k=10)
            self.assertEqual(resp.exit_code, EXIT_OK)
            codes = {a["code"] for a in resp.anomalies}
            self.assertIn("EAGER_LAUNCH_CLIFF", codes)
            self.assertIn("UNFUSED_SWIGLU_FP8_QUANT", codes)
            self.assertIn("UNFUSED_RMSNORM_FP8_QUANT", codes)
            self.assertIn("SERIALIZED_P2P_COPY", codes)

            # traceEvents: null should not crash
            tf_null = Path(td) / "null_trace.json"
            tf_null.write_text(json.dumps({"traceEvents": None}), encoding="utf-8")
            resp_null = run_profile(_FakeBackend(), trace_file=tf_null, top_k=5)
            self.assertEqual(resp_null.exit_code, EXIT_OK)
            self.assertEqual(resp_null.facts["total_kernel_calls"], 0)

    def test_bench_ab_metric_regex(self) -> None:
        resp = run_bench_ab(
            _FakeBackend(),
            baseline_cmd=f"{sys.executable} -c \"print('fps=100.0')\"",
            candidate_cmd=f"{sys.executable} -c \"print('fps=250.0')\"",
            warmup=1,
            iters=3,
            metric_regex=r"fps=([0-9.]+)",
            higher_is_better=True,
        )
        self.assertEqual(resp.exit_code, EXIT_OK)
        self.assertAlmostEqual(resp.facts["speedup"], 2.5, places=3)
        self.assertEqual(resp.facts["verdict"], "faster")

    def test_bench_ab_leases_gpu_and_reaps_timeout(self) -> None:
        backend = _FakeBackend()
        with tempfile.TemporaryDirectory() as td:
            holder = GPULease(lease_dir=Path(td))
            holder.acquire([0], count=1, explicit=True, tag="other-agent")
            try:
                resp_conflict = run_bench_ab(
                    backend,
                    baseline_cmd=f"{sys.executable} -c \"print(1)\"",
                    candidate_cmd=f"{sys.executable} -c \"print(1)\"",
                    warmup=0,
                    iters=1,
                    gpu_ids=[0],
                    lease_dir=Path(td),
                )
                self.assertEqual(resp_conflict.exit_code, EXIT_ENV_FAIL)
            finally:
                holder.release()

            resp_to = run_bench_ab(
                backend,
                baseline_cmd=f"{sys.executable} -c \"import time; time.sleep(20)\"",
                candidate_cmd=f"{sys.executable} -c \"print(1)\"",
                warmup=0,
                iters=1,
                timeout_s=0.3,
                lease_dir=Path(td),
            )
            self.assertEqual(resp_to.exit_code, EXIT_TIMEOUT)


if __name__ == "__main__":
    unittest.main()
