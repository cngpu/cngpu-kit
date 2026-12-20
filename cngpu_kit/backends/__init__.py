"""Backend registry and multi-card auto-detection."""
from __future__ import annotations

from .ascend_910a import Ascend910ABackend
from .base import GPUInfo, HardwareBackend
from .hygon_dcu import HygonDcuBackend, HygonK500Backend, detect_hygon_backend
from .musa_s4000 import MusaS4000Backend
from .musa_s5000 import MusaS5000Backend
from .ppu_810e import Ppu810eBackend

_BACKENDS: dict[str, type[HardwareBackend]] = {
    # Moore Threads MTT S5000 (mp_31)
    "musa_s5000": MusaS5000Backend,
    "mtt-s5000": MusaS5000Backend,
    "mtt_s5000": MusaS5000Backend,
    "s5000": MusaS5000Backend,
    "musa": MusaS5000Backend,
    # Moore Threads MTT S4000 (mp_22)
    "musa_s4000": MusaS4000Backend,
    "mtt-s4000": MusaS4000Backend,
    "mtt_s4000": MusaS4000Backend,
    "s4000": MusaS4000Backend,
    # Alibaba T-Head Zhenwu 810E PPU (ppu_10)
    "ppu_810e": Ppu810eBackend,
    "thead-zhenwu-810e": Ppu810eBackend,
    "thead_zhenwu_810e": Ppu810eBackend,
    "zhenwu-810e": Ppu810eBackend,
    "zw810e": Ppu810eBackend,
    "ppu": Ppu810eBackend,
    "810e": Ppu810eBackend,
    # Hygon DCU Z100 / Z100L (gfx906)
    "hygon_dcu": HygonDcuBackend,
    "dcu-z100": HygonDcuBackend,
    "dcu_z100": HygonDcuBackend,
    "dcu-z100l": HygonDcuBackend,
    "z100": HygonDcuBackend,
    "dcu": HygonDcuBackend,
    "hygon": HygonDcuBackend,
    # Hygon DCU K500SM_AI (gfx928)
    "hygon_k500sm_ai": HygonK500Backend,
    "dcu-k500sm-ai": HygonK500Backend,
    "dcu_k500sm_ai": HygonK500Backend,
    "k500sm_ai": HygonK500Backend,
    "k500": HygonK500Backend,
    # Huawei Ascend 910A (CANN / Atlas A1)
    "ascend_910a": Ascend910ABackend,
    "ascend-910a": Ascend910ABackend,
    "910a": Ascend910ABackend,
    "ascend": Ascend910ABackend,
    "npu": Ascend910ABackend,
}

CANONICAL_CARDS = ("mtt-s5000", "mtt-s4000", "thead-zhenwu-810e", "dcu-z100", "dcu-k500sm-ai", "ascend-910a")


def get_backend(name: str = "auto") -> HardwareBackend:
    key = (name or "auto").strip().lower()
    if key == "auto":
        # Check specific hardware first so S4000 isn't shadowed by generic MUSA detection
        for cls in (MusaS4000Backend, MusaS5000Backend, Ppu810eBackend):
            inst = cls()
            if inst.is_present():
                return inst
        if HygonDcuBackend().is_present():
            return detect_hygon_backend()
        if Ascend910ABackend().is_present():
            return Ascend910ABackend()
        return MusaS5000Backend()
    if key in ("dcu", "hygon", "hygon_dcu") and HygonDcuBackend().is_present():
        return detect_hygon_backend()
    cls = _BACKENDS.get(key)
    if cls is None:
        supported = ", ".join(CANONICAL_CARDS)
        raise ValueError(f"Unsupported backend/card {name!r}; supported cards: auto, {supported}")
    return cls()


__all__ = [
    "Ascend910ABackend",
    "CANONICAL_CARDS",
    "GPUInfo",
    "HardwareBackend",
    "HygonDcuBackend",
    "HygonK500Backend",
    "MusaS4000Backend",
    "MusaS5000Backend",
    "Ppu810eBackend",
    "get_backend",
]
