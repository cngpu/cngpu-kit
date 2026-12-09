from __future__ import annotations

import ast
import ctypes
from datetime import datetime
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

from .base import (
    ProbeResult, VERDICT_ABSENT, VERDICT_INCONCLUSIVE, VERDICT_PRESENT,
    VERDICT_SKIPPED, register_probe,
)


def _result(entry: dict[str, Any], started: float, verdict: str, detail: str, **evidence: Any) -> ProbeResult:
    return ProbeResult(entry['id'], 'static', 'static', verdict, (time.monotonic() - started) * 1000, detail, evidence)


def _spec(name: str):
    try:
        return importlib.util.find_spec(name)
    except (ImportError, ValueError, AttributeError):
        return None


def _package_dir():
    spec = _spec('vllm_musa')
    if spec is None:
        return None
    if spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations)))
    return Path(spec.origin).parent if spec.origin else None


def _guard_active() -> bool:
    return os.environ.get('S5000_OPT_ENABLE') == '1' and _spec('s5000_opt') is not None


@register_probe('static_abi_libmusart4')
def static_abi_libmusart4(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    start = time.monotonic()
    deadline = start + max(timeout_s, 1.0)
    statuses = {}
    for module in ('deep_ep', 'mooncake.engine'):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            statuses[module] = 'timeout'
            continue
        try:
            proc = subprocess.run([sys.executable, '-c', f'import {module}'], capture_output=True, text=True, timeout=remaining)
        except (OSError, subprocess.TimeoutExpired):
            statuses[module] = 'error or timeout'
            continue
        output = proc.stdout + proc.stderr
        if proc.returncode == 0:
            statuses[module] = 'ok'
        elif 'libmusart.so.4' in output:
            statuses[module] = 'libmusart.so.4'
        elif re.search(r"No module named ['\"]" + re.escape(module.split('.')[0]) + r"['\"]", output):
            statuses[module] = 'not installed'
        else:
            statuses[module] = 'import failed: ' + (output.strip().splitlines()[-1] if output.strip() else str(proc.returncode))
    values = statuses.values()
    if 'libmusart.so.4' in values:
        verdict, detail = VERDICT_PRESENT, 'An import failed with libmusart.so.4.'
    elif all(v == 'not installed' for v in values):
        verdict, detail = VERDICT_SKIPPED, 'Neither package is installed.'
    elif all(v in ('ok', 'not installed') for v in values):
        verdict, detail = VERDICT_ABSENT, 'Installed packages imported successfully.'
    else:
        verdict, detail = VERDICT_INCONCLUSIVE, 'An import failed for another reason or timed out.'
    return _result(entry, start, verdict, detail, modules=statuses)


@register_probe('static_vllm_graph_cap')
def static_vllm_graph_cap(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    start = time.monotonic()
    root = _package_dir()
    if root is None:
        return _result(entry, start, VERDICT_SKIPPED, 'vllm_musa is not installed.')
    if _guard_active():
        return _result(entry, start, VERDICT_ABSENT, 's5000_opt runtime guard is enabled.')
    try:
        for path in root.rglob('*.py'):
            source = path.read_text(encoding='utf-8', errors='ignore')
            if 'VLLM_MUSA_AUTO_GRAPH_BUDGET' in source or 'plan_musa_cudagraph_config' in source:
                return _result(entry, start, VERDICT_ABSENT, 'Graph-cap protection found.', path=str(path))
    except OSError as exc:
        return _result(entry, start, VERDICT_INCONCLUSIVE, f'Cannot inspect package: {exc}')
    return _result(entry, start, VERDICT_PRESENT, 'No graph-cap protection found.')


def _meta_val(node: ast.AST) -> bool:
    return (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute)
            and node.value.attr == 'meta' and isinstance(node.slice, ast.Constant)
            and node.slice.value == 'val')


@register_probe('static_vllm_ar_rms_meta_val')
def static_vllm_ar_rms_meta_val(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    start = time.monotonic()
    root = _package_dir()
    path = root / '_inductor/musa_allreduce_rms_fusion.py' if root else None
    if path is None or not path.is_file():
        return _result(entry, start, VERDICT_SKIPPED, 'vllm_musa fusion source is unavailable.')
    if _guard_active():
        return _result(entry, start, VERDICT_ABSENT, 's5000_opt runtime guard is enabled.')
    try:
        tree = ast.parse(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, SyntaxError) as exc:
        return _result(entry, start, VERDICT_INCONCLUSIVE, f'Cannot inspect fusion source: {exc}')
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(_meta_val(target) for target in targets) and node.value is not None and any(_meta_val(n) for n in ast.walk(node.value)):
                return _result(entry, start, VERDICT_ABSENT, 'Fusion propagates meta["val"].', path=str(path))
    return _result(entry, start, VERDICT_PRESENT, 'No propagation of meta["val"] found.', path=str(path))


def _insertion_times(log: str) -> dict[str, float]:
    times: dict[str, float] = {}
    for line in log.splitlines():
        if not re.search(r'\b(load(?:ing|ed)?|insert(?:ing|ed)?|initializ(?:ing|ed|ation)|register(?:ing|ed)?)\b', line, re.I):
            continue
        module = re.search(r'\b(mt_peermem|mt_peer_mem|mtgpu)\b', line, re.I)
        stamp = re.match(r'\s*\[\s*(\d+(?:\.\d+)?)\]', line)
        if not module:
            continue
        if stamp:
            timestamp = float(stamp.group(1))
        else:
            iso = re.match(r'(\d{4}-\d\d-\d\dT\S+)', line)
            syslog = re.match(r'([A-Z][a-z]{2}\s+\d+ \d\d:\d\d:\d\d)', line)
            try:
                if iso:
                    timestamp = datetime.fromisoformat(iso.group(1)).timestamp()
                elif syslog:
                    timestamp = datetime.strptime(f'{datetime.now().year} {syslog.group(1)}', '%Y %b %d %H:%M:%S').timestamp()
                else:
                    continue
            except ValueError:
                continue
        key = 'peer' if module.group(1).lower() != 'mtgpu' else 'mtgpu'
        times.setdefault(key, timestamp)
    return times


@register_probe('static_peermem_boot_order')
def static_peermem_boot_order(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    start = time.monotonic()
    try:
        ib = Path('/sys/class/infiniband')
        if not ib.is_dir() or not any(ib.iterdir()) or not Path('/proc/modules').is_file():
            return _result(entry, start, VERDICT_SKIPPED, 'No InfiniBand adapter or /proc/modules.')
        modules = {line.split()[0] for line in Path('/proc/modules').read_text().splitlines() if line.split()}
    except OSError as exc:
        return _result(entry, start, VERDICT_INCONCLUSIVE, f'Cannot inspect adapters or modules: {exc}')
    if 'mtgpu' not in modules:
        return _result(entry, start, VERDICT_SKIPPED, 'mtgpu is not loaded.')
    if not modules.intersection({'mt_peermem', 'mt_peer_mem'}):
        return _result(entry, start, VERDICT_PRESENT, 'Peer memory module is not loaded.')
    logs = []
    try:
        proc = subprocess.run(['dmesg'], capture_output=True, text=True, timeout=max(0.001, min(3.0, timeout_s)))
        if proc.returncode == 0:
            logs.append(proc.stdout)
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        logs.append(Path('/var/log/kern.log').read_text(errors='ignore'))
    except OSError:
        pass
    for log in logs:
        times = _insertion_times(log)
        if 'mtgpu' in times and 'peer' in times and times['peer'] != times['mtgpu']:
            verdict = VERDICT_PRESENT if times['peer'] < times['mtgpu'] else VERDICT_ABSENT
            return _result(entry, start, verdict, 'Compared module insertion timestamps.', timestamps=times)
    return _result(entry, start, VERDICT_INCONCLUSIVE, 'Peer memory is loaded, but reliable module insertion timestamps are unavailable.')


@register_probe('static_texture2d_linear_pitch')
def static_texture2d_linear_pitch(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    start = time.monotonic()
    driver = None
    for candidate in ('libmusa.so', '/usr/lib/x86_64-linux-gnu/libmusa.so', str(Path(os.environ.get('MUSA_HOME', '/usr/local/musa')) / 'lib/libmusa.so')):
        try:
            driver = ctypes.CDLL(candidate)
            break
        except OSError:
            pass
    if driver is None:
        return _result(entry, start, VERDICT_SKIPPED, 'MUSA driver library is unavailable.')
    dev, val = ctypes.c_int(), ctypes.c_int()
    try:
        if driver.muInit(0) != 0 or driver.muDeviceGet(ctypes.byref(dev), 0) != 0:
            return _result(entry, start, VERDICT_SKIPPED, 'MUSA initialization or device lookup failed.')
        rc = driver.muDeviceGetAttribute(ctypes.byref(val), 72, dev)
    except AttributeError as exc:
        return _result(entry, start, VERDICT_SKIPPED, f'MUSA driver function unavailable: {exc}')
    except OSError as exc:
        return _result(entry, start, VERDICT_INCONCLUSIVE, f'MUSA driver query failed: {exc}')
    if rc != 0:
        return _result(entry, start, VERDICT_INCONCLUSIVE, f'MUSA attribute query returned {rc}.')
    verdict = VERDICT_PRESENT if val.value < 65536 else VERDICT_ABSENT
    return _result(entry, start, verdict, 'Measured maximum texture2D linear pitch.', max_texture2d_linear_pitch=val.value)


@register_probe('static_egl_icd_missing')
def static_egl_icd_missing(entry: dict[str, Any], timeout_s: float) -> ProbeResult:
    start = time.monotonic()
    gpu = Path('/dev/musa0').exists()
    if not gpu:
        try:
            proc = subprocess.run(['mthreads-gmi', '--query-gpu=index,name', '--format=csv,noheader'], capture_output=True, text=True, timeout=max(0.001, min(2.0, timeout_s)))
            gpu = proc.returncode == 0 and bool(proc.stdout.strip())
        except (OSError, subprocess.TimeoutExpired):
            pass
    if not gpu:
        return _result(entry, start, VERDICT_SKIPPED, 'No MUSA GPU detected.')
    files = []
    try:
        for directory in ('/usr/share/glvnd/egl_vendor.d', '/etc/glvnd/egl_vendor.d', '/usr/share/vulkan/icd.d', '/etc/vulkan/icd.d'):
            for path in Path(directory).glob('*.json'):
                if re.search(r'musa|mthreads|moore.?threads', path.name + ' ' + path.read_text(errors='ignore'), re.I):
                    files.append(str(path))
    except OSError as exc:
        return _result(entry, start, VERDICT_INCONCLUSIVE, f'Cannot inspect ICD files: {exc}')
    disabled = os.environ.get('MUJOCO_GL', '').lower() == 'disable'
    verdict = VERDICT_ABSENT if files or disabled else VERDICT_PRESENT
    return _result(entry, start, verdict, 'Checked MUSA EGL/Vulkan ICDs and MUJOCO_GL.', icd_files=files, mujoco_gl_disabled=disabled)
