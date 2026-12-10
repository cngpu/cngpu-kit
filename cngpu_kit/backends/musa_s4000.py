"""Moore Threads MTT S4000 (mp_22 / 48 GiB GDDR6 / MUSA 5.2) backend implementation."""
from __future__ import annotations

from typing import Any

from .musa_s5000 import MusaS5000Backend

S4000_HARDWARE_INVARIANTS: dict[str, Any] = {
    "arch": "mp_22",
    "multiprocessors": 56,
    "vram_gib_per_gpu": 48,
    "memory_type": "GDDR6",
    "l2_cache_mb": 24.0,
    "l2_bandwidth_gb_s": 780.5,
    "gddr6_bandwidth_gb_s": 699.9,
    "bf16_gemm_peak_tflops": 77.35,
    "fp16_gemm_peak_tflops": 76.80,
    "native_fp8": False,
    "pcie_p2p_mpb_gb_s": 45.8,
    "pcie_p2p_node_gb_s": 31.4,
    "mccl_gemm_overlap_pct": "0.5%–3.6% (avoid compute-MCCL overlap on mp_22)",
    "pcie_dma_gemm_overlap_pct": "99.4%–100%",
    "vllm_required_block_size": 32,
}


class MusaS4000Backend(MusaS5000Backend):
    name = "musa_s4000"
    card_id = "mtt_s4000"
    vendor = "Moore Threads"
    arch = "mp_22"
    visible_devices_env = "MUSA_VISIBLE_DEVICES"

    def is_present(self) -> bool:
        if not super().is_present():
            return False
        return any("s4000" in g.name.lower() for g in self.list_gpus())

    def hardware_invariants(self) -> dict[str, Any]:
        return dict(S4000_HARDWARE_INVARIANTS)
