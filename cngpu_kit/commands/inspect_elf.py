"""`cngpu inspect-elf`: pure-stdlib MTGPU ELF .note + llvm-nm ABI & register-spill X-ray."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from typing import Any

from ..backends.base import HardwareBackend
from ..schema import EXIT_ABI_HAZARD, EXIT_ERROR, EXIT_OK, AgentResponse, Timer

ELF_MAGIC = b"\x7fELF"
OFFLOAD_BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
SHT_NOTE = 7
MTGPU_NOTE_OWNER = "MTGPU"
MTGPU_NOTE_TYPE = 0x40

_BB_LABEL_RE = re.compile(r"^(?:BB\d+_\d+|\.L.*|\$L.*)$")
_TRAP_HANDLER_LABEL_RE = re.compile(
    r"^(?:_trap_handler|HandlerEnd|saveContext|recover_regs|mainloop|"
    r"do_command(?:\d+|s)?|command\d+_\w+|dump_temp_reg|read_temp_using_cr|"
    r"write_temp_(?:done|using_cr)|trap_\w+)$"
)
_KERNEL_SUFFIXES = ("_cuda_kernel_forward", "_cuda_kernel_backward", "_ConstCalcProg")


class _MsgPackReader:
    __slots__ = ("buf", "pos", "end")

    def __init__(self, buf: bytes, offset: int = 0, end: int | None = None) -> None:
        self.buf = buf
        self.pos = offset
        self.end = len(buf) if end is None else end

    def _take(self, n: int) -> bytes:
        if self.pos + n > self.end:
            raise ValueError("Truncated MessagePack stream")
        out = self.buf[self.pos : self.pos + n]
        self.pos += n
        return out

    def read(self) -> Any:
        b = self._take(1)[0]
        if b <= 0x7F:
            return b
        if b >= 0xE0:
            return b - 0x100
        if (b & 0xF0) == 0x80:
            return self._read_map(b & 0x0F)
        if (b & 0xF0) == 0x90:
            return [self.read() for _ in range(b & 0x0F)]
        if (b & 0xE0) == 0xA0:
            return self._take(b & 0x1F).decode("utf-8", errors="replace")
        if b == 0xC0:
            return None
        if b == 0xC2:
            return False
        if b == 0xC3:
            return True
        if b == 0xC4:
            return self._take(self._take(1)[0])
        if b == 0xC5:
            return self._take(struct.unpack(">H", self._take(2))[0])
        if b == 0xC6:
            return self._take(struct.unpack(">I", self._take(4))[0])
        if b == 0xCA:
            return struct.unpack(">f", self._take(4))[0]
        if b == 0xCB:
            return struct.unpack(">d", self._take(8))[0]
        if b == 0xCC:
            return self._take(1)[0]
        if b == 0xCD:
            return struct.unpack(">H", self._take(2))[0]
        if b == 0xCE:
            return struct.unpack(">I", self._take(4))[0]
        if b == 0xCF:
            return struct.unpack(">Q", self._take(8))[0]
        if b == 0xD0:
            return struct.unpack(">b", self._take(1))[0]
        if b == 0xD1:
            return struct.unpack(">h", self._take(2))[0]
        if b == 0xD2:
            return struct.unpack(">i", self._take(4))[0]
        if b == 0xD3:
            return struct.unpack(">q", self._take(8))[0]
        if b == 0xD9:
            return self._take(self._take(1)[0]).decode("utf-8", errors="replace")
        if b == 0xDA:
            return self._take(struct.unpack(">H", self._take(2))[0]).decode("utf-8", errors="replace")
        if b == 0xDB:
            return self._take(struct.unpack(">I", self._take(4))[0]).decode("utf-8", errors="replace")
        if b == 0xDC:
            return [self.read() for _ in range(struct.unpack(">H", self._take(2))[0])]
        if b == 0xDD:
            return [self.read() for _ in range(struct.unpack(">I", self._take(4))[0])]
        if b == 0xDE:
            return self._read_map(struct.unpack(">H", self._take(2))[0])
        if b == 0xDF:
            return self._read_map(struct.unpack(">I", self._take(4))[0])
        raise ValueError(f"Unsupported MessagePack byte 0x{b:02x}")

    def _read_map(self, n: int) -> dict[Any, Any]:
        out: dict[Any, Any] = {}
        for _ in range(n):
            k = self.read()
            out[k] = self.read()
        return out


@dataclass
class KernelResource:
    name: str
    temp_regs: int = 0
    attr_regs: int = 0
    shared_regs: int = 0
    private_mem_bytes: int = 0
    shared_mem_bytes: int = 0
    call_flag: bool = False
    has_trap: bool = False
    max_flat_workgroup_size: int = 0
    hazards: list[dict[str, str]] = field(default_factory=list)


@dataclass
class DeviceFunctionInfo:
    symbol: str
    sym_type: str
    params: list[str] = field(default_factory=list)
    return_type: str | None = None
    est_arg_reg_slots: int = 0
    hazards: list[dict[str, str]] = field(default_factory=list)


def _is_device_elf_bytes(hdr: bytes) -> bool:
    if len(hdr) < 20 or hdr[:4] != ELF_MAGIC:
        return False
    endian = "<" if hdr[5] == 1 else ">"
    e_machine = struct.unpack(endian + "H", hdr[18:20])[0]
    return e_machine not in (62, 183)


def extract_offload_device_elfs(raw: bytes) -> tuple[list[tuple[str, bytes]], int]:
    """Extract embedded GPU/device ELF slices and truncated-entry count from a __CLANG_OFFLOAD_BUNDLE__ file."""
    if len(raw) < 32 or raw[:24] != OFFLOAD_BUNDLE_MAGIC:
        return [], 0
    num_bundles = struct.unpack_from("<Q", raw, 24)[0]
    if num_bundles == 0 or num_bundles > 1024:
        return [], 1
    pos = 32
    slices: list[tuple[str, bytes]] = []
    truncated = 0
    for _ in range(num_bundles):
        if pos + 24 > len(raw):
            truncated += 1
            break
        off, sz, tsz = struct.unpack_from("<QQQ", raw, pos)
        pos += 24
        if pos + tsz > len(raw):
            truncated += 1
            break
        triple = raw[pos : pos + tsz].decode("ascii", errors="ignore")
        pos += tsz
        if sz == 0:
            continue
        if off + sz > len(raw):
            truncated += 1
            continue
        if sz >= 20:
            payload = raw[off : off + sz]
            if _is_device_elf_bytes(payload[:20]):
                slices.append((triple, payload))
    return slices, truncated


def is_device_elf(path: Path) -> bool:
    """Return True if path is a GPU/device ELF or Clang offload bundle containing one."""
    try:
        with open(path, "rb") as fh:
            file_size = os.fstat(fh.fileno()).st_size
            hdr = fh.read(32)
            if _is_device_elf_bytes(hdr[:20]):
                return True
            if len(hdr) == 32 and hdr[:24] == OFFLOAD_BUNDLE_MAGIC:
                num_bundles = struct.unpack_from("<Q", hdr, 24)[0]
                if 0 < num_bundles <= 1024:
                    entries: list[tuple[int, int]] = []
                    for _ in range(num_bundles):
                        meta = fh.read(24)
                        if len(meta) < 24:
                            return False
                        off, sz, tsz = struct.unpack("<QQQ", meta)
                        if tsz > 4096:
                            return False
                        fh.seek(tsz, os.SEEK_CUR)
                        if sz >= 20 and off + sz <= file_size:
                            entries.append((off, sz))
                    for off, _sz in entries:
                        fh.seek(off)
                        if _is_device_elf_bytes(fh.read(20)):
                            return True
        return False
    except OSError:
        return False


def parse_mtgpu_note_metadata(elf_bytes: bytes) -> list[dict[str, Any]]:
    if len(elf_bytes) < 64 or elf_bytes[:4] != ELF_MAGIC or elf_bytes[4] != 2:
        return []
    endian = "<" if elf_bytes[5] == 1 else ">"
    e_shoff = struct.unpack_from(endian + "Q", elf_bytes, 40)[0]
    e_shentsize, e_shnum = struct.unpack_from(endian + "HH", elf_bytes, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64:
        return []

    kernels: list[dict[str, Any]] = []
    for i in range(e_shnum):
        sh_off = e_shoff + i * e_shentsize
        if sh_off + 64 > len(elf_bytes):
            break
        sh_type = struct.unpack_from(endian + "I", elf_bytes, sh_off + 4)[0]
        if sh_type != SHT_NOTE:
            continue
        sec_off, sec_size = struct.unpack_from(endian + "QQ", elf_bytes, sh_off + 24)
        pos = sec_off
        sec_end = min(len(elf_bytes), sec_off + sec_size)
        while pos + 12 <= sec_end:
            namesz, descsz, ntype = struct.unpack_from(endian + "III", elf_bytes, pos)
            pos += 12
            name_end = pos + namesz
            if name_end > sec_end:
                break
            owner = elf_bytes[pos:name_end].rstrip(b"\x00").decode("ascii", errors="ignore")
            pos = (name_end + 3) & ~3
            desc_end = pos + descsz
            if desc_end > sec_end:
                break
            if owner == MTGPU_NOTE_OWNER and ntype == MTGPU_NOTE_TYPE and descsz > 0:
                try:
                    decoded = _MsgPackReader(elf_bytes, pos, desc_end).read()
                except Exception:
                    decoded = None
                if isinstance(decoded, dict):
                    ks = decoded.get("mtgpu.kernels")
                    if isinstance(ks, list):
                        for k in ks:
                            if isinstance(k, dict):
                                kernels.append(k)
            pos = (desc_end + 3) & ~3
    return kernels


def _split_top_level_args(arg_str: str) -> list[str]:
    s = arg_str.strip()
    if not s or s == "void":
        return []
    parts: list[str] = []
    depth_angle = 0
    depth_paren = 0
    cur: list[str] = []
    for ch in s:
        if ch == "<":
            depth_angle += 1
        elif ch == ">" and depth_angle > 0:
            depth_angle -= 1
        elif ch == "(":
            depth_paren += 1
        elif ch == ")" and depth_paren > 0:
            depth_paren -= 1
        elif ch == "," and depth_angle == 0 and depth_paren == 0:
            part = "".join(cur).strip()
            if part:
                parts.append(part)
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def extract_cu_return_types(cu_path: Path) -> dict[str, str]:
    ret_map: dict[str, str] = {}
    if not cu_path.is_file():
        return ret_map
    try:
        text = cu_path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ret_map
    pat = re.compile(
        r"(?m)^\s*static\s+(?:(?:WP_NOINLINE|WP_FORCEINLINE|inline|__device__|__host__|CUDA_CALLABLE(?:_DEVICE|_BASE)?)\s+)+"
        r"([A-Za-z_][\w:<>,\s*&]*?)\s+([A-Za-z_]\w*)\s*\("
    )
    for m in pat.finditer(text):
        rtype = " ".join(m.group(1).split())
        ret_map.setdefault(m.group(2), rtype)
    return ret_map


def is_bool_type(t: str | None) -> bool:
    if not t:
        return False
    cleaned = re.sub(r"\b(?:const|volatile|static|inline)\b", "", t).strip()
    return cleaned == "bool"


def _is_pointer_or_array_arg(p: str) -> bool:
    return ("*" in p) or ("&" in p) or ("array_t<" in p) or ("indexedarray_t<" in p) or ("fabricarray_t<" in p)


def _estimate_param_reg_slots(p: str) -> int:
    if "array_t<" in p or "indexedarray_t<" in p:
        return 10
    if "*" in p or "&" in p or "double" in p or "int64" in p or "uint64" in p or "long" in p:
        return 2
    if "mat_t<" in p:
        return 9
    if "vec_t<" in p:
        return 3
    return 1


def _find_llvm_nm(override: str | None = None) -> str | None:
    if override and Path(override).is_file():
        return override
    musa_nm = Path(os.environ.get("MUSA_HOME", "/usr/local/musa")) / "bin" / "llvm-nm"
    if musa_nm.is_file() and os.access(musa_nm, os.X_OK):
        return str(musa_nm)
    return shutil.which("llvm-nm")


def _discover_device_binaries(paths: list[str]) -> list[Path]:
    exts = {".fatbin", ".mubin", ".o", ".elf", ".so"}
    results: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            rp = p.resolve()
            if rp not in seen and is_device_elf(rp):
                seen.add(rp)
                results.append(rp)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if not child.is_file() or child.suffix.lower() not in exts:
                    continue
                rp = child.resolve()
                if rp not in seen and is_device_elf(rp):
                    seen.add(rp)
                    results.append(rp)
    return results


def _companion_cu_path(bin_path: Path) -> Path:
    name = bin_path.name
    for ext in (".cu", ".mu"):
        m = re.sub(r"\.mp\d+\.(?:fatbin|mubin)$", ext, name)
        cand = bin_path.with_name(m) if m != name else bin_path.with_suffix(ext)
        if cand.is_file():
            return cand
    return bin_path.with_suffix(".cu")


def _audit_elf_slice(
    elf_bytes: bytes,
    nm_target_path: Path,
    companion_source: Path,
    llvm_nm_bin: str | None,
    *,
    spill_warn_bytes: int,
    reg_crit_threshold: int,
) -> tuple[list[KernelResource], list[DeviceFunctionInfo]]:
    note_kernels = parse_mtgpu_note_metadata(elf_bytes)
    kernel_names: set[str] = set()
    kernels: list[KernelResource] = []
    for k in note_kernels:
        name = str(k.get(".name", "<unnamed>"))
        kernel_names.add(name)
        kr = KernelResource(
            name=name,
            temp_regs=int(k.get(".temp_reg_count", 0) or 0),
            attr_regs=int(k.get(".attr_reg_count", 0) or 0),
            shared_regs=int(k.get(".shared_reg_count", 0) or 0),
            private_mem_bytes=int(k.get(".private_memory_size", 0) or 0),
            shared_mem_bytes=int(k.get(".shared_memory_size", 0) or 0),
            call_flag=bool(k.get(".call_flag", False)),
            has_trap=bool(k.get(".has_trap", False)),
            max_flat_workgroup_size=int(k.get(".max_flat_workgroup_size", 0) or 0),
        )
        if kr.temp_regs >= reg_crit_threshold and kr.private_mem_bytes > 0:
            kr.hazards.append({
                "severity": "critical",
                "code": "REG240_SPILL_FAULT",
                "kb_id": "S5000-MCC-003",
                "detail": f"temp_regs={kr.temp_regs} (attr={kr.attr_regs}) with priv={kr.private_mem_bytes} B hits mp_31 reg=240+spill Error 700 zone.",
            })
        elif kr.private_mem_bytes >= spill_warn_bytes:
            kr.hazards.append({
                "severity": "warn",
                "code": "HIGH_PRIVATE_SPILL",
                "kb_id": "S5000-MCC-005",
                "detail": f"private_memory_size={kr.private_mem_bytes} B (>= {spill_warn_bytes} B); consider SMEM stack or -mtgpu-max-attr-reg=8.",
            })
        if kr.call_flag:
            kr.hazards.append({
                "severity": "warn",
                "code": "KERNEL_MAKES_DEVICE_CALLS",
                "kb_id": "S5000-MCC-001",
                "detail": "MTGPU .call_flag=true (non-inlined device call; verify no bool/pointer ABI hazard).",
            })
        kernels.append(kr)

    non_inlined: list[DeviceFunctionInfo] = []
    if llvm_nm_bin:
        proc = subprocess.run([llvm_nm_bin, "-C", str(nm_target_path)], capture_output=True, text=True, check=False)
        cu_rets = extract_cu_return_types(companion_source)
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                m = re.match(r"^\s*(?:[0-9a-fA-F]+\s+)?([tT])\s+(.+?)\s*$", line)
                if not m:
                    continue
                sym_type, sym = m.group(1), m.group(2)
                if _BB_LABEL_RE.match(sym) or _TRAP_HANDLER_LABEL_RE.match(sym):
                    continue
                if sym in kernel_names or any(sym.endswith(s) for s in _KERNEL_SUFFIXES):
                    continue
                if "(" in sym and sym.endswith(")"):
                    lp = sym.find("(")
                    base_name = sym[:lp].split("::")[-1].strip()
                    params = _split_top_level_args(sym[lp + 1 : -1])
                else:
                    base_name = sym.split("::")[-1].strip()
                    params = []
                rtype = cu_rets.get(base_name)
                slots = sum(_estimate_param_reg_slots(p) for p in params)
                info = DeviceFunctionInfo(
                    symbol=sym,
                    sym_type=sym_type,
                    params=params,
                    return_type=rtype,
                    est_arg_reg_slots=slots,
                )
                if is_bool_type(rtype):
                    info.hazards.append({
                        "severity": "critical",
                        "code": "NONINLINED_BOOL_RETURN",
                        "kb_id": "S5000-MCC-001",
                        "detail": "Non-inlined device function returns bool (i1) — miscompiles across call boundary on mcc 5.2.",
                    })
                bool_args = [p for p in params if is_bool_type(p)]
                if bool_args:
                    info.hazards.append({
                        "severity": "critical",
                        "code": "NONINLINED_BOOL_ARG",
                        "kb_id": "S5000-MCC-001",
                        "detail": f"Non-inlined device function takes bool arg(s): {bool_args}.",
                    })
                if slots > 8 and any(_is_pointer_or_array_arg(p) for p in params[1:]):
                    info.hazards.append({
                        "severity": "critical",
                        "code": "NONINLINED_TRAILING_PTR_SPILL",
                        "kb_id": "S5000-MCC-002",
                        "detail": f"Non-inlined device function has ~{slots} arg reg slots with pointer/array arg (mcc 5.2 Error 700/716 risk).",
                    })
                non_inlined.append(info)

    return kernels, non_inlined


def audit_single_binary(
    bin_path: Path,
    llvm_nm_bin: str | None,
    *,
    spill_warn_bytes: int = 512,
    reg_crit_threshold: int = 240,
) -> dict[str, Any]:
    raw = bin_path.read_bytes()
    companion_source = _companion_cu_path(bin_path)
    kernels: list[KernelResource] = []
    non_inlined: list[DeviceFunctionInfo] = []
    binary_hazards: list[dict[str, str]] = []

    if raw[:24] == OFFLOAD_BUNDLE_MAGIC:
        slices, truncated = extract_offload_device_elfs(raw)
        if truncated > 0 or not slices:
            binary_hazards.append({
                "severity": "critical",
                "code": "TRUNCATED_OFFLOAD_BUNDLE",
                "detail": f"Offload bundle has {truncated} truncated entry(ies) and {len(slices)} valid device ELF slice(s).",
            })
        with tempfile.TemporaryDirectory(prefix="cngpu_unbundle_") as tmpd:
            for idx, (_triple, elf_bytes) in enumerate(slices):
                tmp_elf = Path(tmpd) / f"slice_{idx}.elf"
                if llvm_nm_bin:
                    tmp_elf.write_bytes(elf_bytes)
                ks, fns = _audit_elf_slice(
                    elf_bytes,
                    tmp_elf,
                    companion_source,
                    llvm_nm_bin,
                    spill_warn_bytes=spill_warn_bytes,
                    reg_crit_threshold=reg_crit_threshold,
                )
                kernels.extend(ks)
                non_inlined.extend(fns)
    else:
        kernels, non_inlined = _audit_elf_slice(
            raw,
            bin_path,
            companion_source,
            llvm_nm_bin,
            spill_warn_bytes=spill_warn_bytes,
            reg_crit_threshold=reg_crit_threshold,
        )

    return {
        "path": str(bin_path),
        "size_bytes": len(raw),
        "kernels": [asdict(k) for k in kernels],
        "non_inlined_functions": [asdict(fn) for fn in non_inlined],
        "binary_hazards": binary_hazards,
    }


def run_inspect_elf(
    backend: HardwareBackend,
    paths: list[str],
    *,
    llvm_nm: str | None = None,
    strict: bool = False,
    spill_warn_bytes: int = 512,
    reg_crit_threshold: int = 240,
    top_k: int = 15,
) -> AgentResponse:
    timer = Timer()
    binaries = _discover_device_binaries(paths)
    if not binaries:
        return AgentResponse(
            command="inspect-elf",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=f"No MUSA/device ELF binaries found under: {paths}",
        )

    nm_bin = _find_llvm_nm(llvm_nm)
    all_kernels: list[dict[str, Any]] = []
    all_non_inlined: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    critical_count = 0
    warn_count = 0

    for bp in binaries:
        rep = audit_single_binary(
            bp,
            nm_bin,
            spill_warn_bytes=spill_warn_bytes,
            reg_crit_threshold=reg_crit_threshold,
        )
        for h in rep.get("binary_hazards", []):
            if h["severity"] == "critical":
                critical_count += 1
            else:
                warn_count += 1
            anomalies.append({**h, "binary": bp.name, "symbol": "<binary>"})
        for k in rep["kernels"]:
            k["binary"] = bp.name
            all_kernels.append(k)
            for h in k["hazards"]:
                if h["severity"] == "critical":
                    critical_count += 1
                else:
                    warn_count += 1
                anomalies.append({**h, "binary": bp.name, "symbol": k["name"]})
        for fn in rep["non_inlined_functions"]:
            fn["binary"] = bp.name
            all_non_inlined.append(fn)
            for h in fn["hazards"]:
                if h["severity"] == "critical":
                    critical_count += 1
                else:
                    warn_count += 1
                anomalies.append({**h, "binary": bp.name, "symbol": fn["symbol"]})

    # Sort worst kernels by (private_mem_bytes, temp_regs) descending
    top_kernels = sorted(
        all_kernels,
        key=lambda k: (k["private_mem_bytes"], k["temp_regs"]),
        reverse=True,
    )[:top_k]

    next_actions: list[str] = []
    if critical_count > 0:
        next_actions.append("Run `cngpu kb match --tag mcc` to apply verified mcc 5.2 fixes (always_inline, -mtgpu-early-inline-all=false, -mtgpu-max-attr-reg=8).")
    if nm_bin is None:
        anomalies.append({
            "severity": "info",
            "code": "LLVM_NM_NOT_FOUND",
            "message": "llvm-nm not found; checked MTGPU .note register/spill metadata only (symbol ABI check skipped).",
        })

    status = "fail" if (strict and critical_count > 0) else ("warn" if (critical_count > 0 or warn_count > 0) else "ok")
    exit_code = EXIT_ABI_HAZARD if (strict and critical_count > 0) else EXIT_OK
    summary = (
        f"Audited {len(binaries)} device ELF(s), {len(all_kernels)} kernel(s), "
        f"{len(all_non_inlined)} non-inlined device func(s): "
        f"{critical_count} critical, {warn_count} warn."
    )
    return AgentResponse(
        command="inspect-elf",
        backend=backend.name,
        status=status,
        exit_code=exit_code,
        elapsed_ms=timer.elapsed_ms,
        summary=summary,
        facts={
            "binaries_scanned": len(binaries),
            "kernels_total": len(all_kernels),
            "non_inlined_total": len(all_non_inlined),
            "critical_hazards": critical_count,
            "warn_hazards": warn_count,
            "llvm_nm": nm_bin,
            "top_register_spill_kernels": top_kernels,
            "non_inlined_functions": all_non_inlined[:top_k],
        },
        anomalies=anomalies[:50],
        next_actions=next_actions,
    )


def format_inspect_elf_human(resp: AgentResponse) -> str:
    f = resp.facts
    if not f:
        return f"[cngpu inspect-elf] status={resp.status}: {resp.summary}"
    lines = [
        f"[cngpu inspect-elf] {resp.summary}",
        f"{'Kernel':<48} {'Regs':>5} {'Attr':>5} {'Priv B':>8} {'SMEM B':>8} {'Call':>5}",
        "-" * 85,
    ]
    for k in f.get("top_register_spill_kernels", []):
        name = k["name"]
        if len(name) > 47:
            name = name[:44] + "..."
        lines.append(
            f"{name:<48} {k['temp_regs']:>5} {k['attr_regs']:>5} "
            f"{k['private_mem_bytes']:>8} {k['shared_mem_bytes']:>8} {str(k['call_flag']):>5}"
        )
    if resp.anomalies:
        lines.append("Hazards (top 15):")
        for a in resp.anomalies[:15]:
            lines.append(f"  - [{a['severity'].upper()}] {a['code']} ({a.get('binary', '')}:{a.get('symbol', '')}): {a.get('detail') or a.get('message')}")
    return "\n".join(lines)
