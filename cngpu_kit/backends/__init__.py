"""Backend registry and auto-detection."""
from __future__ import annotations

from .base import GPUInfo, HardwareBackend
from .musa_s5000 import MusaS5000Backend

_BACKENDS: dict[str, type[HardwareBackend]] = {
    "musa_s5000": MusaS5000Backend,
    "s5000": MusaS5000Backend,
    "musa": MusaS5000Backend,
}


def get_backend(name: str = "auto") -> HardwareBackend:
    key = (name or "auto").strip().lower()
    if key == "auto":
        s5000 = MusaS5000Backend()
        return s5000
    cls = _BACKENDS.get(key)
    if cls is None:
        supported = ", ".join(sorted(_BACKENDS))
        raise ValueError(f"Unsupported backend {name!r}; supported: auto, {supported}")
    return cls()


__all__ = ["GPUInfo", "HardwareBackend", "MusaS5000Backend", "get_backend"]
