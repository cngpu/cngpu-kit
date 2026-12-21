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
from types import SimpleNamespace
from unittest import mock

from cngpu_kit.backends.base import GPUInfo, HardwareBackend
from cngpu_kit.cli import main
from cngpu_kit.commands import _roofline_worker as worker
from cngpu_kit.commands.roofline import analyze_roofline, format_roofline_human, run_roofline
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
from cngpu_kit.schema import EXIT_ABI_HAZARD, EXIT_ENV_FAIL, EXIT_ERROR, EXIT_OK, EXIT_TIMEOUT, SCHEMA_VERSION


class HygonK500BackendTests(unittest.TestCase):
    def test_k500_identity_and_memory_in_mib(self) -> None:
        from cngpu_kit.backends import get_backend, MusaS4000Backend, MusaS5000Backend, Ppu810eBackend
        from cngpu_kit.backends.hygon_dcu import HygonK500Backend

        def card(series, used, utilization, total="65520"):
            return {
                "Card Series": series,
                "vram Total Memory (MiB)": total,
                "vram Total Used Memory (MiB)": used,
                "HCU use (%)": utilization,
            }

        report = {
            "card2": card("K500SM_AI", "37", "3.3"),
            "card0": card("K500SM_AI", "2", "0.0"),
            "card1": card("Z100", "2", "0.0", "32768"),
            "card3": card("K500SM_AI", "unavailable", "0.0"),
        }
        with mock.patch("cngpu_kit.backends.hygon_dcu.shutil.which", return_value="hy-smi"), mock.patch(
            "cngpu_kit.backends.hygon_dcu._run_cmd", return_value=(0, json.dumps(report), "")
        ):
            backend = get_backend("dcu-k500sm-ai")
            self.assertIsInstance(backend, HygonK500Backend)
            self.assertTrue(backend.is_present())
            self.assertIsInstance(get_backend("dcu"), HygonK500Backend)
            with mock.patch.object(MusaS4000Backend, "is_present", return_value=False), mock.patch.object(
                MusaS5000Backend, "is_present", return_value=False
            ), mock.patch.object(Ppu810eBackend, "is_present", return_value=False):
                self.assertIsInstance(get_backend("auto"), HygonK500Backend)
            facts, _, _ = backend.collect_doctor_facts()
            self.assertEqual(facts["card"], "dcu-k500sm-ai")
            self.assertEqual(facts["hardware_invariants"]["arch"], "gfx928")
            self.assertEqual(facts["gpus"]["count"], 2)
            self.assertEqual(facts["gpus"]["idle_indices"], [0])
            self.assertEqual(facts["gpus"]["busy_indices"], [2])
            self.assertEqual(facts["gpus"]["devices"][1]["memory_total_mib"], 65520)
            self.assertEqual(facts["gpus"]["devices"][1]["utilization_pct"], 3)

    def test_k500_detection_requires_exact_product_series(self) -> None:
        from cngpu_kit.backends.hygon_dcu import HygonK500Backend

        backend = HygonK500Backend()
        for output in ("not json", "[]", '{"card0":{"Card Series":"K100"}}'):
            with mock.patch("cngpu_kit.backends.hygon_dcu.shutil.which", return_value="hy-smi"), mock.patch(
                "cngpu_kit.backends.hygon_dcu._run_cmd", return_value=(0, output, "")
            ):
                self.assertFalse(backend.is_present())

        with mock.patch("cngpu_kit.backends.hygon_dcu.shutil.which", return_value="hy-smi"), mock.patch(
            "cngpu_kit.backends.hygon_dcu._run_cmd",
            return_value=(0, '{"card0":{"Card Series":"K500SM_AI"}}', ""),
        ):
            self.assertTrue(backend.is_present())
            self.assertEqual(backend.list_gpus(), [])

    def test_k500_optional_utilization_preserves_devices(self) -> None:
        report = {}
        values = [None, "N/A", "unknown", "-0.9", "100.9", True, "NaN", "inf", "0.0", "100.0", "3.3"]
        for index, value in enumerate(values):
            info = {
                "Card Series": " K500SM_AI ",
                "vram Total Memory (MiB)": "65520",
                "vram Total Used Memory (MiB)": "2",
            }
            if value is not None:
                info["HCU use (%)"] = value
            report[f"card{index}"] = info

        with mock.patch("cngpu_kit.backends.hygon_dcu.shutil.which", return_value="hy-smi"), mock.patch(
            "cngpu_kit.backends.hygon_dcu._run_cmd", return_value=(0, json.dumps(report), "")
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["--card", "dcu-k500sm-ai", "doctor", "--require-gpu", "--json"])
            self.assertEqual(rc, EXIT_OK)
            gpus = json.loads(buf.getvalue())["facts"]["gpus"]
            self.assertEqual(gpus["count"], len(values))
            self.assertEqual([d["utilization_pct"] for d in gpus["devices"]], [None] * 8 + [0, 100, 3])

    def test_hygon_auto_requires_confirmed_series(self) -> None:
        from cngpu_kit.backends import MusaS4000Backend, MusaS5000Backend, Ppu810eBackend

        csv = (0, "device,total,used\ncard0,32768,2", "")
        for result, recognized in (
            ((1, "", "JSON failed"), False),
            ((124, "", "timed out"), False),
            ((0, "invalid json", ""), False),
            ((0, '{"card0":{"Card Series":"K100-AI"}}', ""), False),
            ((0, '{"card0":{"Card Series":"Z100L"}}', ""), True),
        ):
            with self.subTest(result=result):
                def run_cmd(args, **kwargs):
                    return result if "--json" in args else csv

                with mock.patch("cngpu_kit.backends.hygon_dcu.shutil.which", return_value="hy-smi"), mock.patch(
                    "cngpu_kit.backends.hygon_dcu._run_cmd", side_effect=run_cmd
                ), mock.patch.object(MusaS4000Backend, "is_present", return_value=False), mock.patch.object(
                    MusaS5000Backend, "is_present", return_value=False
                ), mock.patch.object(Ppu810eBackend, "is_present", return_value=False):
                    for card in ("auto", "dcu", "dcu-z100"):
                        buf = io.StringIO()
                        with redirect_stdout(buf):
                            rc = main(["--card", card, "doctor", "--require-gpu", "--json"])
                        response = json.loads(buf.getvalue())
                        if card == "dcu-z100" or recognized:
                            self.assertEqual(rc, EXIT_OK)
                            self.assertEqual(response["facts"]["card"], "dcu-z100")
                        else:
                            self.assertEqual(rc, EXIT_ERROR)
                            self.assertEqual(response["backend"], "unknown")
                            self.assertIn("card series could not be identified", response["summary"])


class MissingCardCatalogTests(unittest.TestCase):
    def test_missing_card_does_not_return_s5000_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            cards = root / "cards"
            cards.mkdir()
            (cards / "mtt-s5000.json").write_text(json.dumps({
                "id": "mtt-s5000", "projects": [{"name": "s5000-infra"}],
            }), encoding="utf-8")
            with mock.patch("cngpu_kit.data_store.get_data_root", return_value=(root, "test")):
                catalog = load_catalog("dcu_k500sm_ai")
                self.assertEqual(catalog["card"]["id"], "dcu-k500sm-ai")
                self.assertEqual(catalog["projects"], [])
                self.assertEqual(load_catalog("mtt_s5000")["projects"][0]["name"], "s5000-infra")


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
        for e in entries:
            self.assertIn(e.get("verified_by"), ("local-hw", "upstream-reported"))

    def test_kb_match_symptoms(self) -> None:
        m_ccd = match_errata("CUDA error 700 in ccd_kernel")
        self.assertTrue(any(e["id"] == "S5000-MCC-003" for e in m_ccd[:3]))

        m_flex = match_errata("collision_flex SROAPass compile hang")
        self.assertEqual(m_flex[0]["id"], "S5000-MCC-004")

        m_userq = match_errata("MUSA_USERQ=1 mudnnNonzero deadlock")
        self.assertEqual(m_userq[0]["id"], "S5000-COMM-003")

        m_tex = match_errata("cuTexObjectCreate 4K EXR pitch 65408")
        self.assertEqual(m_tex[0]["id"], "S5000-TEX-001")

    def test_catalog_contains_all_verified_s5000_projects(self) -> None:
        cat = load_catalog()
        names = {p["name"] for p in cat["projects"]}
        self.assertEqual(
            names,
            {"s5000-infra", "s5000-sim-lab", "cycles_musa", "commx_musa", "deepinfer_musa", "specserve_musa", "cngpu-kit"},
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
        names = [p["name"] for p in data["facts"]["projects"]]
        self.assertIn("s5000-sim-lab", names)
        self.assertIn("cngpu-kit", names)

    def test_kb_show(self) -> None:
        rc, data = self._run_cli(["kb", "show", "S5000-SIM-001", "--json"])
        self.assertEqual(rc, EXIT_OK)
        self.assertIn("enable_mempools_at_init", data["facts"]["entry"]["fix"])


class TestRoofline(unittest.TestCase):
    def setUp(self):
        self.raw = {
            "status": "ok",
            "device": {"name": "Test PPU", "backend_type": "cuda", "device_index": 1, "vram_gib": 96},
            "memory_sweep": [
                {"tensor_mb": size, "rw_mb": 2 * size, "bw_gbs": bw}
                for size, bw in [(4, 900), (16, 3000), (32, 2100), (64, 1800), (256, 900), (512, 1100)]
            ],
            "compute": {
                "fp32": {"status": "ok", "peak_tflops": 20},
                "bf16": {"status": "ok", "peak_tflops": 77},
                "fp16": {"status": "ok", "peak_tflops": 80},
                "int8": {"status": "ok", "peak_tops": 0.5},
                "fp8": {"status": "unsupported", "reason": "no kernel"},
            },
            "launch_overhead": {"eager_us_per_op": 12, "graph_status": "unsupported",
                                "graph_reason": "no capture"},
            "pcie": {"pinned_h2d_gbs": 21, "pinned_d2h_gbs": 18, "pageable_h2d_gbs": 12},
        }

    def test_analysis(self):
        result = analyze_roofline(self.raw)
        self.assertEqual(result["hbm_bw_gbs"], 1000)
        self.assertEqual(result["peak_l2_bw_gbs"], 3000)
        # Ignore pre-peak drops and the sample exactly at 70%.
        self.assertEqual(result["inferred_l2_cliff_mb"], 128)
        self.assertEqual(result["ridge_point_flops_per_byte"], {"bf16": 77, "fp16": 80, "fp8": None})
        self.assertTrue(result["int8_scalar_fallback_suspected"])
        self.assertTrue(result["launch_cliff_warning"])
        draft = result["hardware_invariants_draft"]
        self.assertEqual(draft["int8_gemm_peak_tops"], 0.5)
        self.assertEqual(draft["vram_gib_per_gpu"], 96)
        self.assertEqual(draft["pcie_pinned_d2h_gb_s"], 18)
        self.assertIsNone(draft["fp8_gemm_peak_tflops"])
        self.assertIsNone(draft["graph_launch_us"])

    def test_thresholds_and_partial_samples(self):
        self.raw["memory_sweep"] = [{"tensor_mb": 64, "bw_gbs": 500}, {"tensor_mb": 32, "bw_gbs": 650},
                                    {"tensor_mb": 256, "status": "unsupported"}]
        self.raw["compute"]["bf16"] = {"status": "unsupported"}
        self.raw["compute"]["int8"]["peak_tops"] = 40
        self.raw["compute"]["fp8"] = {"status": "ok", "peak_tflops": 128}
        self.raw["launch_overhead"] = {"graph_status": "ok", "graph_us_per_op": 2,
                                       "eager_us_per_op": 8, "launch_cliff_ratio": 4}
        result = analyze_roofline(self.raw)
        self.assertEqual(result["hbm_bw_gbs"], 500)
        self.assertIsNone(result["inferred_l2_cliff_mb"])
        self.assertEqual(result["ridge_point_flops_per_byte"]["fp8"], 256)
        self.assertFalse(result["int8_scalar_fallback_suspected"])
        self.assertTrue(result["launch_cliff_warning"])
        self.raw["compute"]["int8"]["peak_tops"] = 39
        self.assertTrue(analyze_roofline(self.raw)["int8_scalar_fallback_suspected"])
        self.raw["compute"]["int8"]["status"] = "unsupported"
        self.assertFalse(analyze_roofline(self.raw)["int8_scalar_fallback_suspected"])
        empty = analyze_roofline({})
        self.assertFalse(empty["launch_cliff_warning"])
        self.assertTrue(all(val is None for val in empty["hardware_invariants_draft"].values()))

    @mock.patch("cngpu_kit.commands.roofline.collect_environment", return_value={"hostname": "test"})
    @mock.patch("cngpu_kit.commands.roofline.subprocess.run")
    def test_cli_snapshot(self, run, collect):
        run.return_value = subprocess.CompletedProcess([], 0, "vendor banner\n" + json.dumps(self.raw) + "\ndone", "")
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(buf):
            path = Path(tmp) / "nested" / "report.json"
            rc = main(["--card", "ppu", "roofline", "--quick", "--device", "cuda", "--gpu", "1",
                       "--timeout", "42", "--out", str(path), "--json"])
            self.assertEqual(rc, EXIT_OK)
            data = json.loads(buf.getvalue())
            self.assertEqual(json.loads(path.read_text()), data)
            self.assertEqual(data["artifacts"][0]["path"], str(path))
        collect.assert_called_once_with(card_id="thead_zhenwu_810e")
        self.assertEqual(run.call_args.args[0], [sys.executable, "-m", "cngpu_kit.commands._roofline_worker",
                                                "--device", "cuda", "--gpu", "1", "--quick"])
        self.assertEqual(run.call_args.kwargs["timeout"], 42)
        self.assertEqual(data["schema_version"], SCHEMA_VERSION)
        self.assertEqual(data["command"], "roofline")
        self.assertEqual(data["backend"], "cuda")
        self.assertEqual(data["status"], "warn")
        self.assertEqual(data["facts"]["environment"], {"hostname": "test"})
        self.assertEqual(data["facts"]["analysis"]["hbm_bw_gbs"], 1000)
        self.assertEqual(data["facts"]["compute"], self.raw["compute"])
        self.assertEqual({a["code"] for a in data["anomalies"]},
                         {"INT8_SCALAR_FALLBACK", "EAGER_LAUNCH_CLIFF", "PINNED_PCIE_ADVANTAGE"})
        self.assertTrue(data["next_actions"])

    @mock.patch("cngpu_kit.commands.roofline.collect_environment", return_value={})
    @mock.patch("cngpu_kit.commands.roofline.subprocess.run")
    def test_cli_worker_failure(self, run, collect):
        for error in ("No module named 'torch'", "No available accelerator"):
            with self.subTest(error=error), redirect_stdout(io.StringIO()) as buf:
                run.return_value = subprocess.CompletedProcess([], 2, json.dumps({"status": "fail", "error": error}), "")
                rc = main(["--card", "s5000", "--json", "roofline"])
                self.assertEqual(rc, EXIT_ENV_FAIL)
                data = json.loads(buf.getvalue())
                self.assertEqual(data["status"], "fail")
                self.assertEqual(data["exit_code"], EXIT_ENV_FAIL)
                self.assertIn(error, data["summary"])
                self.assertNotIn("analysis", data["facts"])
        run.side_effect = subprocess.TimeoutExpired("worker", 180)
        resp = run_roofline(_FakeBackend())
        self.assertEqual(resp.exit_code, EXIT_TIMEOUT)
        self.assertIn("timed out", format_roofline_human(resp))

    def test_detection_and_ppu_memory(self):
        torch = SimpleNamespace(__version__="test", cuda=mock.Mock(), mlu=mock.Mock(),
                                npu=mock.Mock(), musa=mock.Mock())
        torch.musa.is_available.return_value = False
        torch.npu.is_available.return_value = False
        with mock.patch.object(worker.importlib, "import_module") as imports:
            self.assertEqual(worker.Accelerator.detect(torch, "auto").kind, "mlu")
            self.assertEqual(imports.call_args_list,
                             [mock.call("torch_musa"), mock.call("torch_npu"), mock.call("torch_mlu")])
            imports.reset_mock()
            dev = worker.Accelerator.detect(torch, "cuda")
            imports.assert_not_called()
        torch.cuda.mem_get_info.return_value = (100 * 1024**3, 96 * 1024**3)
        torch.cuda.get_device_properties.return_value = SimpleNamespace(name="PPU", major=8, minor=0)
        props = dev.get_device_properties(0)
        self.assertIsNone(props["free_gib"])
        self.assertEqual(props["vram_gib"], 96)
        self.assertEqual(props["arch"], "8.0")

    def test_memory_sizes_and_timer_fallback(self):
        torch = mock.Mock()
        dev = worker.Accelerator(torch, "cuda")
        dev.target = "cuda:0"
        torch.cuda.Event.return_value.elapsed_time.return_value = 15
        rows = worker.memory_sweep(dev, {"vram_gib": 1}, quick=True)
        self.assertEqual([r["tensor_mb"] for r in rows], [4, 16, 32, 64])
        self.assertEqual(rows[0]["timer"], "event")
        self.assertAlmostEqual(rows[0]["bw_gbs"], 8 * 1024**2 / 1e6)
        torch.cuda.Event.return_value.elapsed_time.return_value = 0
        with mock.patch.object(worker.time, "perf_counter", side_effect=[0, 0.02]):
            self.assertEqual(dev.measure(lambda: None, 0, 2), {"ms": 10, "timer": "wall", "iters": 2})

    def test_graph_replay_and_missing_graph_api(self):
        api = mock.MagicMock(spec=["CUDAGraph", "Stream", "stream", "current_stream", "graph", "synchronize"])
        torch = mock.Mock(cuda=api)
        dev = worker.Accelerator(torch, "cuda")
        dev.target = "cuda:0"
        x = torch.zeros.return_value
        x.item.side_effect = [413, 2413]
        with mock.patch.object(worker.time, "perf_counter", side_effect=[0, 0.004, 1, 1.004]):
            launch = worker.launch_overhead(dev, quick=True)
        self.assertEqual(api.CUDAGraph.return_value.replay.call_count, 20)
        self.assertEqual(x.add_.call_count, 10 + 400 + 3 + 100)
        self.assertAlmostEqual(launch["graph_us_per_op"], 2)
        self.assertAlmostEqual(launch["launch_cliff_ratio"], 5)
        dev.api = SimpleNamespace()
        result = dev.try_graph_capture(x, 100)
        self.assertEqual(result["graph_status"], "unsupported")
        self.assertIn("No graph", result["graph_reason"])
        self.assertNotIn("graph_us_per_op", result)

    def test_pcie_transfers_and_pin_failure(self):
        torch = mock.Mock()
        pinned, gpu1, pageable, gpu2 = (mock.Mock() for _ in range(4))
        torch.ones.side_effect = [pinned, gpu1, pageable, gpu2]
        dev = worker.Accelerator(torch, "cuda")
        dev.target = "cuda:0"
        with mock.patch.object(worker.time, "perf_counter", side_effect=[0, 0.05] * 4):
            result = worker.pcie_bandwidth(dev, quick=True)
        for mode, host, gpu in (("pinned", pinned, gpu1), ("pageable", pageable, gpu2)):
            gpu.copy_.assert_called_with(host, non_blocking=mode == "pinned")
            host.copy_.assert_called_with(gpu, non_blocking=mode == "pinned")
            for direction in ("h2d", "d2h"):
                self.assertAlmostEqual(result[f"{mode}_{direction}_gbs"], 64 * 1024**2 / 1e7)
        torch.ones.side_effect = [RuntimeError("no pinning"), pageable, gpu2]
        result = worker.pcie_bandwidth(dev, quick=True)
        self.assertEqual(result["pinned"]["status"], "unsupported")
        self.assertNotIn("pinned_h2d_gbs", result)
        self.assertGreater(result["pageable_h2d_gbs"], 0)

    def test_fp8_operand_layouts(self):
        torch = mock.Mock()
        dev = worker.Accelerator(torch, "musa")
        dev.target = "musa:0"
        deep = mock.Mock()
        with mock.patch.dict(sys.modules, {"deep_gemm": deep}):
            worker._fp8_op(dev, "deep_gemm.fp8_gemm_nt", 512, 4096, 4096)()
        self.assertEqual([c.args[0] for c in torch.ones.call_args_list], [(512, 32), (32, 32)])
        sa = deep.get_mn_major_tma_aligned_tensor.return_value
        self.assertIs(deep.fp8_gemm_nt.call_args.args[0][1], sa)
        worker._fp8_op(dev, "torch._scaled_mm", 512, 4096, 4096)()
        self.assertIs(torch._scaled_mm.call_args.args[1], torch.randn.return_value.to.return_value.t.return_value)

    def test_fp8_selects_fastest_supported_op(self):
        def measure(dev, dtype, op, shape, quick):
            if dtype != "fp8":
                raise NotImplementedError(dtype)
            if op == "torch._scaled_mm" and shape[0] == 512:
                raise RuntimeError("unsupported shape")
            return {"status": "ok", "tflops": 160 if op == "torch._scaled_mm" else 140}

        with mock.patch.object(worker, "_gemm", side_effect=measure):
            report = worker.compute_sweep(mock.Mock(), quick=True)
        self.assertEqual(report["fp8"]["backend_op"], "torch._scaled_mm")
        self.assertEqual(report["fp8"]["peak_tflops"], 160)
        self.assertEqual(report["fp8"]["results"][0]["backend_op"], "deep_gemm.fp8_gemm_nt")
        self.assertEqual(report["int8"]["status"], "unsupported")
        self.assertIn("NotImplementedError", report["int8"]["reason"])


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


class TestIntegrationAndHardening(unittest.TestCase):
    def test_doctor_status_severity_exit_code_consistency(self) -> None:
        from cngpu_kit.commands.doctor import run_doctor

        class _ZeroGpuBackend(_FakeBackend):
            def collect_doctor_facts(self, quick: bool = False, *, require_gpu: bool = False):
                anoms = [{"severity": "error" if require_gpu else "warn", "code": "NO_MUSA_GPU_DETECTED", "message": "0 GPUs"}]
                return {"gpus": {"count": 0, "idle_indices": []}, "python_packages": {}}, anoms, []

        r_soft = run_doctor(_ZeroGpuBackend(gpus=[]), require_gpu=False)
        self.assertEqual(r_soft.status, "warn")
        self.assertEqual(r_soft.exit_code, EXIT_OK)
        self.assertEqual(r_soft.anomalies[0]["severity"], "warn")

        r_req = run_doctor(_ZeroGpuBackend(gpus=[]), require_gpu=True)
        self.assertEqual(r_req.status, "fail")
        self.assertEqual(r_req.exit_code, EXIT_ENV_FAIL)
        self.assertEqual(r_req.anomalies[0]["severity"], "error")

    def test_main_global_exception_returns_json_envelope(self) -> None:
        from unittest import mock

        buf = io.StringIO()
        with mock.patch("cngpu_kit.cli.run_doctor", side_effect=PermissionError("simulated /tmp/cngpu-leases EACCES")):
            with redirect_stdout(buf):
                rc = main(["doctor", "--json"])
        self.assertEqual(rc, 1)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["status"], "fail")
        self.assertEqual(data["exit_code"], 1)
        self.assertIn("PermissionError", data["summary"])
        self.assertEqual(data["facts"]["exception_type"], "PermissionError")

    def test_opt_commands_and_graph_budget(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["opt", "graph-budget", "--layers", "48", "--max-seqs", "256", "--json"])
        self.assertEqual(rc, EXIT_OK)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["facts"]["cudagraph_mode"], "FULL_DECODE_ONLY")
        self.assertLessEqual(data["facts"]["estimated_live_graphs"], 1750)
        self.assertTrue(data["facts"]["would_overflow_1900_default"])

        buf_en = io.StringIO()
        with redirect_stdout(buf_en):
            rc_en = main(["opt", "enable", "--layers", "48", "--disable", "kvio", "--json"])
        self.assertEqual(rc_en, EXIT_OK)
        env = json.loads(buf_en.getvalue())["facts"]["env"]
        self.assertEqual(env["S5000_OPT_ENABLE"], "1")
        self.assertEqual(env["S5000_OPT_DISABLE_KVIO"], "1")
        self.assertEqual(env["VLLM_MUSA_AUTO_GRAPH_BUDGET"], "1")

    def test_cngpu_yaml_manifest_discovery_in_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo_dir = Path(td) / "demo-gpu-repo"
            repo_dir.mkdir()
            (repo_dir / "cngpu.yaml").write_text(
                "\n".join([
                    "schema_version: cngpu-manifest/v1",
                    "name: demo-gpu-repo",
                    "repo: https://github.com/cngpu/demo-gpu-repo",
                    "hardware: mtt-s5000",
                    "status: verified",
                    "summary: Synthetic plugin repo for manifest test.",
                    "scope:",
                    "  - custom-ops",
                    "frameworks:",
                    "  - PyTorch",
                    "capabilities:",
                    "  python_package: nonexistent_demo_pkg",
                    "  unlocks_commands:",
                    "    - cngpu doctor (demo plugin)",
                ]),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["catalog", "--manifest-dir", td, "--json"])
            self.assertEqual(rc, EXIT_OK)
            data = json.loads(buf.getvalue())
            names = {p["name"]: p for p in data["facts"]["projects"]}
            self.assertIn("demo-gpu-repo", names)
            self.assertEqual(names["demo-gpu-repo"]["source"], "manifest")
            self.assertFalse(names["demo-gpu-repo"]["installed"])
            self.assertEqual(names["demo-gpu-repo"]["unlocks_commands"], ["cngpu doctor (demo plugin)"])

    def test_verify_media_png_header_and_missing(self) -> None:
        import zlib

        def _make_png(w: int, h: int, rows: list[bytes]) -> bytes:
            def chunk(ctype: bytes, payload: bytes) -> bytes:
                return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)

            ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
            raw = b"".join(b"\x00" + r for r in rows)
            return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

        with tempfile.TemporaryDirectory() as td:
            good = Path(td) / "good.png"
            good.write_bytes(_make_png(2, 2, [b"\x00\x00\x00\xff\xff\xff", b"\x10\x80\xf0\xf0\x20\x10"]))
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["verify-media", str(good), "--json"])
            self.assertEqual(rc, EXIT_OK)
            d = json.loads(buf.getvalue())
            self.assertEqual(d["facts"]["files"][0]["width"], 2)
            self.assertEqual(d["facts"]["files"][0]["height"], 2)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["verify-media", str(Path(td) / "missing.png"), "--json"])
            self.assertEqual(rc2, 1)

    def test_s5000_opt_delegation_in_profile_and_doctor(self) -> None:
        import types
        from unittest import mock
        from cngpu_kit.backends.musa_s5000 import MusaS5000Backend

        fake_pkg = types.ModuleType("s5000_opt")
        fake_prof = types.ModuleType("s5000_opt.profiler")
        fake_prof._summarize = lambda events, acts: {
            "activities": acts,
            "total_gpu_ms": 1.234,
            "graph_replays": 2,
            "kernels": [{"kernel": "fake_gemm", "calls": 3, "total_gpu_ms": 1.234, "mean_gpu_us": 411.3, "gpu_percent": 100.0}],
            "findings": [{"name": "Eager Launch Cliff", "evidence": ["tiny_k"], "action": "Set S5000_OPT_ENABLE=1"}],
        }
        fake_doc = types.ModuleType("s5000_opt.doctor")
        fake_doc.run_doctor = lambda: {
            "libraries": {"libmusa.so": {"loadable": True}},
            "mcc": {"path": "/usr/local/musa/bin/mcc", "version": "mcc 5.2.0"},
            "gpu": {"device_count": 1, "devices": [{"driver_attributes": {"VMM_SUPPORTED": True}}]},
            "rdma": {"mt_peermem": True, "rocev2_ports": [{"adapter": "mlx5_0", "port": "1", "state": "ACTIVE", "rate": "400 Gb/sec"}]},
            "abi": {"deep_ep": {"status": "ok"}, "mooncake": {"status": "ok"}},
            "jit_cache": {"moe_fusion": {"path": "/tmp/x", "writable": True, "shared_objects": 1, "empty_files": []}},
        }
        with mock.patch.dict(sys.modules, {"s5000_opt": fake_pkg, "s5000_opt.profiler": fake_prof, "s5000_opt.doctor": fake_doc}):
            with tempfile.TemporaryDirectory() as td:
                tf = Path(td) / "t.json"
                tf.write_text(json.dumps({"traceEvents": []}), encoding="utf-8")
                resp_p = run_profile(_FakeBackend(), trace_file=tf, top_k=5)
                self.assertEqual(resp_p.facts["profiler_provider"], "s5000_opt")
                self.assertEqual(resp_p.anomalies[0]["code"], "EAGER_LAUNCH_CLIFF")

            backend = MusaS5000Backend()
            with mock.patch.object(backend, "list_gpus", return_value=[GPUInfo(0, "MTT S5000", 0, 81920)]):
                facts, _anoms, _acts = backend.collect_doctor_facts(quick=False)
            self.assertEqual(facts["doctor_provider"], "s5000_opt")
            self.assertEqual(facts["musa"]["driver_attributes"]["VMM_SUPPORTED"], 1)
            self.assertIn("jit_cache", facts)


class TestSelftestAndFix(unittest.TestCase):
    def test_errata_probe_and_apply_schema(self) -> None:
        from cngpu_kit.probes import list_registered_probes

        registered = set(list_registered_probes())
        entries = load_errata()
        self.assertEqual(len(entries), 21)
        exec_count = 0
        for e in entries:
            self.assertIn("probe", e)
            self.assertIn("apply", e)
            self.assertIn(e["probe"]["kind"], ("static", "micro", "none"))
            if e["probe"]["kind"] != "none":
                exec_count += 1
                self.assertIn(e["probe"]["impl"], registered)
        self.assertGreaterEqual(exec_count, 10)

    def test_selftest_four_state_and_diff_regression(self) -> None:
        from cngpu_kit.commands.selftest import diff_selftest_matrices

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["selftest", "--suite", "static", "--json"])
        self.assertEqual(rc, EXIT_OK)
        data = json.loads(buf.getvalue())
        self.assertIn("environment", data["facts"])
        self.assertIn("counts", data["facts"])
        for row in data["facts"]["results"]:
            self.assertIn(row["verdict"], ("present", "absent", "skipped", "inconclusive"))

        # Verify skipped is NEVER folded into absent and diff detects fixed & regressed
        base = {
            "environment": {"driver_version": "5.2.0-server"},
            "results": [
                {"kb_id": "S5000-MCC-006", "verdict": "present"},
                {"kb_id": "S5000-LLM-004", "verdict": "absent"},
                {"kb_id": "S5000-SIM-001", "verdict": "skipped"},
            ],
        }
        curr = {
            "environment": {"driver_version": "5.3.0-server"},
            "results": [
                {"kb_id": "S5000-MCC-006", "verdict": "absent"},
                {"kb_id": "S5000-LLM-004", "verdict": "present"},
                {"kb_id": "S5000-SIM-001", "verdict": "skipped"},
            ],
        }
        diff = diff_selftest_matrices(base, curr)
        self.assertEqual(diff["fixed"], ["S5000-MCC-006"])
        self.assertEqual(diff["regressed"], ["S5000-LLM-004"])
        self.assertIn("driver_version", diff["environment_diff"])

    def test_fix_show_and_apply_passthrough(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["fix", "show", "S5000-MCC-006", "--json"])
        self.assertEqual(rc, EXIT_OK)
        d = json.loads(buf.getvalue())
        self.assertIn("-simplifycfg-hoist-common=false", " ".join(d["facts"]["build_flags"]))

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["fix", "apply", "S5000-SIM-003", "--json", "--", sys.executable, "-c", "import os; print(os.environ.get('MUJOCO_GL'))"])
        self.assertEqual(rc2, EXIT_OK)
        d2 = json.loads(buf2.getvalue())
        self.assertEqual(d2["facts"]["stdout_tail"].strip(), "disable")

    def test_archived_s5000_baseline_snapshot_valid(self) -> None:
        snap_path = (
            Path(__file__).resolve().parent.parent
            / "cngpu_kit" / "data_snapshot" / "baselines" / "mtt-s5000" / "musa520-2026-12-spyzss.json"
        )
        self.assertTrue(snap_path.is_file())
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        self.assertEqual(snap["schema_version"], "cngpu-selftest/v1")
        self.assertEqual(snap["environment"]["driver_version"], "5.2.0-server")
        self.assertIn("probe_envs", snap["environment"])
        self.assertEqual(len(snap["results"]), 21)
        self.assertEqual(snap["counts"]["absent"], 0)
        self.assertGreaterEqual(snap["counts"]["present"], 9)
        self.assertEqual(sum(snap["counts"].values()), 21)

    def test_uncalibrated_probe_absent_is_downgraded_to_inconclusive(self) -> None:
        from unittest import mock
        from cngpu_kit.commands.selftest import run_selftest, run_single_entry_probe
        from cngpu_kit.probes.base import VERDICT_ABSENT, VERDICT_INCONCLUSIVE, ProbeResult

        fake_absent = lambda entry, timeout_s: ProbeResult(
            entry["id"], "static", "static", VERDICT_ABSENT, 1.0, "negative test"
        )
        uncal_entry = {
            "id": "S5000-TEST-UNCAL",
            "title": "Uncalibrated probe test",
            "probe": {"kind": "static", "suite": "static", "impl": "fake_uncal", "timeout_s": 5, "calibrated_positive": None},
        }
        cal_entry = {
            "id": "S5000-TEST-CAL",
            "title": "Calibrated probe test",
            "probe": {
                "kind": "static",
                "suite": "static",
                "impl": "fake_cal",
                "timeout_s": 5,
                "calibrated_positive": {"date": "2026-12-09", "env": "S5000", "evidence": "reproduced present"},
            },
        }
        with mock.patch("cngpu_kit.commands.selftest.get_probe", return_value=fake_absent):
            res_uncal = run_single_entry_probe(uncal_entry)
            self.assertEqual(res_uncal.verdict, VERDICT_INCONCLUSIVE)
            self.assertEqual(res_uncal.evidence.get("uncalibrated_raw_verdict"), VERDICT_ABSENT)
            self.assertIn("no recorded positive calibration", res_uncal.detail)

            res_cal = run_single_entry_probe(cal_entry)
            self.assertEqual(res_cal.verdict, VERDICT_ABSENT)

        with mock.patch("cngpu_kit.commands.selftest.load_errata", return_value=[uncal_entry]), \
             mock.patch("cngpu_kit.commands.selftest.get_probe", return_value=fake_absent):
            resp = run_selftest(_FakeBackend())
            self.assertEqual(resp.facts["counts"]["absent"], 0)
            self.assertEqual(resp.facts["counts"]["inconclusive"], 1)

    def test_selftest_experimental_probes_isolated_from_main_counts(self) -> None:
        from cngpu_kit.probes import get_probe

        expected_exp = {
            "S5000-MCC-001": "micro_mcc_noninlined_bool",
            "S5000-MCC-003": "micro_mcc_reg240_spill",
            "S5000-MCC-004": "micro_mcc_early_inline_sroa",
            "S5000-SIM-001": "micro_warp_mempool_growth",
        }
        for impl in expected_exp.values():
            self.assertIsNotNone(get_probe(impl))

        # Default selftest must NOT include experimental block
        buf_def = io.StringIO()
        with redirect_stdout(buf_def):
            rc_def = main(["selftest", "--suite", "static", "--json"])
        self.assertEqual(rc_def, EXIT_OK)
        d_def = json.loads(buf_def.getvalue())
        self.assertNotIn("experimental", d_def["facts"])

        # --experimental runs all 4 probes in separate `experimental` block without changing main counts
        buf_exp = io.StringIO()
        with redirect_stdout(buf_exp):
            rc_exp = main(["selftest", "--suite", "static", "--experimental", "--json"])
        self.assertEqual(rc_exp, EXIT_OK)
        d_exp = json.loads(buf_exp.getvalue())
        self.assertEqual(d_exp["facts"]["counts"], d_def["facts"]["counts"])
        exp_map = {r["kb_id"]: r["experimental_impl"] for r in d_exp["facts"]["experimental"]}
        self.assertEqual(exp_map, expected_exp)
        self.assertEqual(sum(d_exp["facts"]["experimental_counts"].values()), 4)


class TestCapabilitiesAndCardLayout(unittest.TestCase):
    def test_cap_search_show_and_check_builtin_s5000(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["cap", "search", "batch camera", "--json"])
        self.assertEqual(rc, EXIT_OK)
        d = json.loads(buf.getvalue())
        self.assertEqual(d["facts"]["card"], "mtt-s5000")
        self.assertGreaterEqual(d["facts"]["count"], 1)
        self.assertEqual(d["facts"]["capabilities"][0]["id"], "s5000-batch-camera")

        buf_moe = io.StringIO()
        with redirect_stdout(buf_moe):
            rc_moe = main(["cap", "search", "--task", "gemm", "--json"])
        self.assertEqual(rc_moe, EXIT_OK)
        ids = {c["id"] for c in json.loads(buf_moe.getvalue())["facts"]["capabilities"]}
        self.assertIn("s5000-bf16-gemm", ids)
        self.assertIn("s5000-fp8-gemm", ids)

        buf_show = io.StringIO()
        with redirect_stdout(buf_show):
            rc_show = main(["cap", "show", "s5000-fp8-gemm", "--json"])
        self.assertEqual(rc_show, EXIT_OK)
        cap = json.loads(buf_show.getvalue())["facts"]["capability"]
        self.assertIn("gemm_fp8_blockwise_1x128x128", cap["snippet"])
        self.assertIn("verify_release_12shapes.py", cap["verify_cmd"])

        # Non-existent local module fails cap check cleanly with EXIT_ENV_FAIL
        buf_chk = io.StringIO()
        with redirect_stdout(buf_chk):
            rc_chk = main(["cap", "check", "s5000-specserve", "--json"])
        self.assertEqual(rc_chk, EXIT_ENV_FAIL)
        self.assertFalse(json.loads(buf_chk.getvalue())["facts"]["ready"])

    def test_cap_aggregates_cngpu_yaml_provides(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo_dir = Path(td) / "extra-s5000-pack"
            (repo_dir / "ops").mkdir(parents=True)
            (repo_dir / "ops" / "demo.py").write_text("x = 1\n", encoding="utf-8")
            (repo_dir / "cngpu.yaml").write_text(
                "\n".join([
                    "schema_version: cngpu-manifest/v1",
                    "name: extra-s5000-pack",
                    "repo: https://github.com/cngpu/extra-s5000-pack",
                    "hardware: mtt-s5000",
                    "status: verified",
                    "summary: Extra plugin pack.",
                    "provides:",
                    "  - id: s5000-demo-op",
                    "    name: Demo Custom Op",
                    "    tasks: [demo, custom-op]",
                    "    repo_path: ops/demo.py",
                    "    verify_cmd: python3 ops/demo.py",
                ]),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["cap", "search", "demo", "--manifest-dir", td, "--json"])
            self.assertEqual(rc, EXIT_OK)
            caps = json.loads(buf.getvalue())["facts"]["capabilities"]
            self.assertEqual(caps[0]["id"], "s5000-demo-op")
            self.assertEqual(caps[0]["source"], "manifest")
            self.assertTrue(caps[0]["available"])

            buf_chk = io.StringIO()
            with redirect_stdout(buf_chk):
                rc_chk = main(["cap", "check", "s5000-demo-op", "--manifest-dir", td, "--json"])
            self.assertEqual(rc_chk, EXIT_OK)
            self.assertTrue(json.loads(buf_chk.getvalue())["facts"]["ready"])


class TestMultiCardPacks(unittest.TestCase):
    def test_ppu_s4000_dcu_packs_cap_kb_catalog_selftest(self) -> None:
        from cngpu_kit.probes import list_registered_probes

        registered = set(list_registered_probes())
        for impl in (
            "static_ppu_envsetup",
            "static_ppu_hgcc_arch",
            "static_ppu_alloc_conf",
            "static_ppu_cpfs_cache",
            "micro_ppu_meminfo_quirk",
            "micro_ppu_batch_drift",
        ):
            self.assertIn(impl, registered)

        for card_flag, expected_card, cap_query, expected_cap_id, kb_query, expected_kb_id in (
            ("ppu", "thead-zhenwu-810e", "int8", "ppu-int8-dit", "BAREX_ERR_MR", "PPU-RDMA-001"),
            ("s4000", "mtt-s4000", "block-size", "s4000-opt-runtime", "block-size 16", "S4000-VLLM-001"),
            ("dcu-z100", "dcu-z100", "w8a16", "dcu-z100-w8a16-gemv", "VLLM_DCU_W8A16_SILU_MUL", "DCU-VLLM-002"),
            ("910a", "ascend-910a", "qwen", "ascend-910a-qwen-image", "aclnnUpsampleNearestExact2d", "ASCEND910A-OP-001"),
        ):
            buf_cap = io.StringIO()
            with redirect_stdout(buf_cap):
                rc_cap = main(["--card", card_flag, "cap", "search", cap_query, "--json"])
            self.assertEqual(rc_cap, EXIT_OK)
            d_cap = json.loads(buf_cap.getvalue())
            self.assertEqual(d_cap["facts"]["card"], expected_card)
            self.assertEqual(d_cap["facts"]["capabilities"][0]["id"], expected_cap_id)

            buf_kb = io.StringIO()
            with redirect_stdout(buf_kb):
                rc_kb = main(["--card", card_flag, "kb", "match", kb_query, "--json"])
            self.assertEqual(rc_kb, EXIT_OK)
            d_kb = json.loads(buf_kb.getvalue())
            self.assertEqual(d_kb["facts"]["card"], expected_card)
            self.assertEqual(d_kb["facts"]["matches"][0]["id"], expected_kb_id)

            buf_cat = io.StringIO()
            with redirect_stdout(buf_cat):
                rc_cat = main(["--card", card_flag, "catalog", "--json"])
            self.assertEqual(rc_cat, EXIT_OK)
            d_cat = json.loads(buf_cat.getvalue())
            self.assertEqual(d_cat["facts"]["card"]["id"], expected_card)

            # Selftest must never emit `absent` on uncalibrated non-S5000 packs
            buf_st = io.StringIO()
            with redirect_stdout(buf_st):
                rc_st = main(["--card", card_flag, "selftest", "--json"])
            self.assertEqual(rc_st, EXIT_OK)
            d_st = json.loads(buf_st.getvalue())
            self.assertEqual(d_st["facts"]["counts"]["absent"], 0)

    def test_ppu_uncalibrated_probe_negative_downgrades_to_inconclusive(self) -> None:
        import os
        from unittest import mock
        from cngpu_kit.commands.selftest import run_single_entry_probe
        from cngpu_kit.probes.base import VERDICT_INCONCLUSIVE

        entries = {e["id"]: e for e in load_errata(card_id="thead_zhenwu_810e")}
        self.assertEqual(len(entries), 10)
        calibrated_ids = {"PPU-ENV-001", "PPU-HGCC-001", "PPU-MEM-001", "PPU-DET-001"}
        for eid, e in entries.items():
            if eid in calibrated_ids:
                self.assertIsNotNone(e["probe"].get("calibrated_positive"), f"{eid} should have live calibration")
            else:
                self.assertIsNone(e["probe"].get("calibrated_positive"), f"{eid} should remain uncalibrated")

        # Even if PPU host check is mocked true and alloc_conf is clean (raw absent),
        # calibration gate MUST downgrade to inconclusive.
        with mock.patch("cngpu_kit.probes.ppu_probes._has_ppu_host", return_value=True), \
             mock.patch.dict(os.environ, {"PYTORCH_CUDA_ALLOC_CONF": ""}, clear=False):
            res = run_single_entry_probe(entries["PPU-VMM-001"])
        self.assertEqual(res.verdict, VERDICT_INCONCLUSIVE)
        self.assertEqual(res.evidence.get("uncalibrated_raw_verdict"), "absent")

    def test_ppu_backend_delegates_to_ppu_opt_doctor_and_manifest(self) -> None:
        import types
        from unittest import mock
        from cngpu_kit.backends.ppu_810e import Ppu810eBackend

        fake_pkg = types.ModuleType("ppu_opt")
        fake_doc = types.ModuleType("ppu_opt.doctor")
        fake_doc.run_doctor = lambda: {
            "summary": {"ok": 5, "warn": 1, "fail": 0},
            "checks": [
                {"name": "ppu_sdk", "status": "ok", "summary": "PPU_SDK 2.0.0"},
                {"name": "envsetup", "status": "warn", "summary": "envsetup.sh not sourced", "remediation": "source /usr/local/PPU_SDK/envsetup.sh"},
            ],
        }
        with mock.patch.dict(sys.modules, {"ppu_opt": fake_pkg, "ppu_opt.doctor": fake_doc}):
            backend = Ppu810eBackend()
            with mock.patch.object(backend, "list_gpus", return_value=[GPUInfo(0, "PPU-ZW810E", 0, 98304)]):
                facts, anoms, acts = backend.collect_doctor_facts(quick=False)
        self.assertEqual(facts["doctor_provider"], "ppu_opt")
        self.assertEqual(len(anoms), 1)
        self.assertEqual(anoms[0]["code"], "PPU_ENVSETUP")
        self.assertIn("envsetup.sh", acts[0])

    def test_archived_zhenwu810e_baseline_snapshot_and_ppu_smi_parser(self) -> None:
        from cngpu_kit.backends.ppu_810e import _parse_ppu_smi_q

        snap_path = (
            Path(__file__).resolve().parent.parent
            / "cngpu_kit" / "data_snapshot" / "baselines" / "thead-zhenwu-810e" / "ppusdk200-2026-12-spyzss.json"
        )
        self.assertTrue(snap_path.is_file())
        snap = json.loads(snap_path.read_text(encoding="utf-8"))
        self.assertEqual(snap["schema_version"], "cngpu-selftest/v1")
        self.assertEqual(snap["backend"], "ppu_810e")
        self.assertEqual(snap["environment"]["gpu_model"], "PPU-ZW810E")
        self.assertEqual(snap["environment"]["ppu_sdk_version"], "2.0.0-715aa1")
        self.assertEqual(snap["environment"]["driver_version"], "2.1.0-ra1f23041713")
        self.assertEqual(len(snap["results"]), 10)
        self.assertEqual(sum(snap["counts"].values()), 10)
        self.assertGreaterEqual(snap["counts"]["present"], 3)

        sample_q = "\n".join([
            "Driver Version : 2.1.0-ra1f23041713",
            "HGGC Version   : 13.0",
            "SDK Version    : 2.0.0-715aa1",
            "PPU 00000000:0B:00.0",
            "    Product Name : PPU-ZW810E",
            "    Memory Usage",
            "        Total : 98304 MiB",
            "        Used  : 1 MiB",
            "    Utilization",
            "        Ppu   : 0 %",
        ])
        meta, gpus = _parse_ppu_smi_q(sample_q)
        self.assertEqual(meta["driver_version"], "2.1.0-ra1f23041713")
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0].name, "PPU-ZW810E")
        self.assertEqual(gpus[0].memory_total_mib, 98304)
        self.assertTrue(gpus[0].is_idle)


class TestCapabilitySchemaAndGuard(unittest.TestCase):
    def test_all_card_capabilities_have_aligned_required_fields(self) -> None:
        from cngpu_kit.commands.kb import load_capabilities

        required_nonempty = ("id", "card", "title", "name", "kind", "type", "summary", "source_repo", "verified_by")
        for card_id in ("mtt_s5000", "thead_zhenwu_810e", "mtt_s4000", "dcu_z100", "ascend_910a"):
            caps = load_capabilities(card_id=card_id)
            self.assertGreater(len(caps), 0, f"Empty capabilities for {card_id}")
            for c in caps:
                for field in required_nonempty:
                    val = c.get(field)
                    self.assertTrue(isinstance(val, str) and val.strip(), f"{card_id}/{c.get('id')} missing {field!r}")
                self.assertEqual(c["title"], c["name"])
                self.assertIsInstance(c.get("tasks"), list)
                self.assertGreater(len(c["tasks"]), 0)

    def test_guard_uncalibrated_pass_downgrades_to_inconclusive(self) -> None:
        from unittest import mock
        from cngpu_kit.commands.guard import (
            GUARD_FAIL,
            GUARD_INCONCLUSIVE,
            GUARD_PASS,
            GuardResult,
            run_guard,
            run_single_guard,
        )

        fake_pass = lambda spec, timeout_s, degraded: GuardResult(
            spec["id"], spec["capability_id"], spec["title"], GUARD_PASS, 2.0,
            measured=1200.0, unit="GB/s", baseline_value=1300.0, min_value=1000.0, accuracy_ok=True, detail="ok",
        )
        uncal_spec = {
            "id": "s5000-guard-test-uncal",
            "capability_id": "s5000-bf16-gemm",
            "title": "Uncalibrated guard",
            "impl": "fake_guard_uncal",
            "unit": "GB/s",
            "baseline_value": 1300.0,
            "min_value": 1000.0,
            "calibrated_regression": None,
        }
        cal_spec = {
            **uncal_spec,
            "id": "s5000-guard-test-cal",
            "calibrated_regression": {"date": "2026-12-10", "evidence": "degraded config failed"},
        }
        with mock.patch.dict("cngpu_kit.commands.guard._GUARD_REGISTRY", {"fake_guard_uncal": fake_pass}):
            res_uncal = run_single_guard(uncal_spec)
            self.assertEqual(res_uncal.verdict, GUARD_INCONCLUSIVE)
            self.assertEqual(res_uncal.evidence.get("uncalibrated_raw_verdict"), GUARD_PASS)

            res_cal = run_single_guard(cal_spec)
            self.assertEqual(res_cal.verdict, GUARD_PASS)

        # Degraded fail returns exit_code=3 (EXIT_CHECK_FAIL)
        fake_fail = lambda spec, timeout_s, degraded: GuardResult(
            spec["id"], spec["capability_id"], spec["title"], GUARD_FAIL, 2.0,
            measured=20.0, unit="GB/s", baseline_value=1300.0, min_value=1000.0, accuracy_ok=True, detail="regressed",
        )
        with mock.patch("cngpu_kit.commands.guard.load_guards", return_value=[cal_spec]), \
             mock.patch.dict("cngpu_kit.commands.guard._GUARD_REGISTRY", {"fake_guard_uncal": fake_fail}):
            resp = run_guard(_FakeBackend())
            self.assertEqual(resp.exit_code, 3)
            self.assertEqual(resp.facts["counts"]["fail"], 1)

    def test_guard_list_cli_and_cap_check_with_guard_wiring(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["guard", "list", "--json"])
        self.assertEqual(rc, EXIT_OK)
        d = json.loads(buf.getvalue())
        self.assertGreaterEqual(d["facts"]["count"], 4)
        ids = {g["id"] for g in d["facts"]["guards"]}
        self.assertIn("s5000-guard-bf16-gemm", ids)
        self.assertIn("s5000-guard-moe-fusion", ids)
        self.assertIn("s5000-guard-batch-camera", ids)

    def test_data_status_and_local_update(self) -> None:
        from unittest import mock
        from cngpu_kit.data_store import BUNDLED_SNAPSHOT_DIR, update_data_cache

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["data", "status", "--json"])
        self.assertEqual(rc, EXIT_OK)
        d = json.loads(buf.getvalue())
        self.assertEqual(d["facts"]["source_repo"], "cngpu/cngpu-data")
        self.assertEqual(d["facts"]["counts"]["cards"], 26)
        self.assertEqual(d["facts"]["counts"]["errata"], 54)
        self.assertEqual(d["facts"]["counts"]["capabilities"], 39)
        self.assertNotEqual(d["facts"]["commit"], "unknown")

        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "cache"
            meta = update_data_cache(ref="test-ref", source=BUNDLED_SNAPSHOT_DIR, target_dir=target)
            self.assertEqual(meta["ref"], "test-ref")
            self.assertTrue((target / "cards" / "index.json").is_file())
            self.assertTrue((target / "_snapshot.json").is_file())
            with mock.patch("cngpu_kit.data_store.USER_CACHE_DIR", target), \
                 mock.patch("cngpu_kit.commands.data_cmd.USER_CACHE_DIR", target):
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = main(["data", "status", "--json"])
                self.assertEqual(rc2, EXIT_OK)
                d2 = json.loads(buf2.getvalue())
                self.assertEqual(d2["facts"]["active_source"], "user-cache")
                self.assertEqual(d2["facts"]["ref"], "test-ref")

    def test_ascend_910a_npu_smi_parser_and_doctor(self) -> None:
        import os
        from unittest import mock
        from cngpu_kit.backends.ascend_910a import Ascend910ABackend, _parse_npu_smi_info

        sample_npu_smi = "\n".join([
            "+------------------------------------------------------------------------------------------------+",
            "| npu-smi 24.1.rc2                 Version: 24.1.rc2                                             |",
            "+---------------------------+---------------+----------------------------------------------------+",
            "| NPU   Name                | Health        | Power(W)    Temp(C)           Hugepages-Usage(page)|",
            "| Chip                      | Bus-Id        | AICore(%)   Memory-Usage(MB)  HBM-Usage(MB)        |",
            "+===========================+===============+====================================================+",
            "| 0     Ascend910B          | OK            | 65.4        39                0    / 0             |",
            "| 0                         | 0000:C1:00.0  | 0           1250 / 15052      12   / 32768         |",
            "+===========================+===============+====================================================+",
            "| 1     Ascend910B          | OK            | 66.1        40                12   / 15052         |",
            "| 0                         | 0000:81:00.0  | 15          1280 / 15052      18400 / 32768        |",
            "+===========================+===============+====================================================+",
        ])
        meta, gpus = _parse_npu_smi_info(sample_npu_smi)
        self.assertEqual(meta["npu_smi_version"], "24.1.rc2")
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0].name, "Ascend910B")
        self.assertEqual(gpus[0].memory_total_mib, 32768)
        self.assertEqual(gpus[0].memory_used_mib, 12)
        self.assertTrue(gpus[0].is_idle)
        self.assertEqual(gpus[1].memory_used_mib, 18400)
        self.assertFalse(gpus[1].is_idle)

        backend = Ascend910ABackend()
        with mock.patch("cngpu_kit.backends.ascend_910a.shutil.which", return_value="/usr/local/bin/npu-smi"), \
             mock.patch("cngpu_kit.backends.ascend_910a._run_cmd", return_value=(0, sample_npu_smi, "")), \
             mock.patch.dict(os.environ, {"ACL_OP_COMPILER_CACHE_DIR": ""}, clear=False):
            facts, anoms, acts = backend.collect_doctor_facts(quick=True)
        self.assertEqual(facts["card"], "ascend-910a")
        self.assertEqual(facts["gpus"]["count"], 2)
        self.assertEqual(facts["gpus"]["idle_indices"], [0])
        self.assertEqual(facts["gpus"]["busy_indices"], [1])
        codes = {a["code"] for a in anoms}
        self.assertIn("ASCEND_910A_SMI_FAMILY_STRING", codes)
        self.assertIn("ASCEND_EPHEMERAL_OP_CACHE", codes)
        self.assertTrue(any("ACL_OP_COMPILER_CACHE_DIR" in a for a in acts))


if __name__ == "__main__":
    unittest.main()
