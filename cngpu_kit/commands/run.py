"""`cngpu run`: GPU lease locking, isolated env, timeout watchdog, RSS/VRAM slope, and clean reap."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any

from ..backends.base import HardwareBackend
from ..schema import (
    EXIT_ENV_FAIL,
    EXIT_ERROR,
    EXIT_OK,
    EXIT_TIMEOUT,
    AgentResponse,
    Timer,
    truncate_text,
)

DEFAULT_LEASE_DIR = Path("/tmp/cngpu-leases")


class GPULease:
    """Advisory flock-based GPU lease so parallel agents never collide on the same card."""

    def __init__(self, lease_dir: Path = DEFAULT_LEASE_DIR) -> None:
        self.lease_dir = lease_dir
        self._handles: list[tuple[int, Any, Path]] = []

    def acquire(
        self,
        candidate_gpu_ids: list[int],
        count: int,
        explicit: bool = False,
        tag: str = "",
    ) -> list[int]:
        try:
            created = not self.lease_dir.exists()
            self.lease_dir.mkdir(parents=True, exist_ok=True)
            if created:
                try:
                    os.chmod(self.lease_dir, 0o777)
                except OSError:
                    pass
        except OSError as exc:
            raise RuntimeError(
                f"Cannot create GPU lease dir {self.lease_dir} ({exc}); pass --lease-dir /tmp/cngpu-leases-$USER"
            ) from exc
        acquired: list[int] = []
        for gid in candidate_gpu_ids:
            if len(acquired) >= count:
                break
            lock_path = self.lease_dir / f"gpu-{gid}.lock"
            try:
                flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(lock_path, flags, 0o666)
                try:
                    os.fchmod(fd, 0o666)
                except OSError:
                    pass
                fh = os.fdopen(fd, "r+", encoding="utf-8")
            except OSError as exc:
                self.release()
                raise RuntimeError(
                    f"Cannot open GPU lease file {lock_path} ({exc}); pass --lease-dir /tmp/cngpu-leases-$USER"
                ) from exc
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fh.close()
                if explicit:
                    self.release()
                    raise RuntimeError(f"GPU {gid} is currently leased by another cngpu run ({lock_path})")
                continue
            fh.seek(0)
            fh.truncate()
            meta = {"gpu_id": gid, "pid": os.getpid(), "ts": time.time(), "tag": tag}
            fh.write(json.dumps(meta) + "\n")
            fh.flush()
            self._handles.append((gid, fh, lock_path))
            acquired.append(gid)

        if len(acquired) < count:
            self.release()
            raise RuntimeError(
                f"Could not lease {count} GPU(s) from candidates {candidate_gpu_ids}; "
                f"only {len(acquired)} unlocked."
            )
        return acquired

    def release(self) -> None:
        for _, fh, _ in self._handles:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                fh.close()
            except OSError:
                pass
        self._handles.clear()

    def __enter__(self) -> GPULease:
        return self

    def __exit__(self, *_: Any) -> None:
        self.release()


def _read_tree_rss_mb(root_pid: int) -> float:
    """Sum VmRSS (MiB) for root_pid and all descendant processes via /proc."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return 0.0
    children: dict[int, list[int]] = {}
    rss_by_pid: dict[int, float] = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            text = (entry / "status").read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        ppid = None
        rss_kb = 0.0
        for line in text.splitlines():
            if line.startswith("PPid:"):
                try:
                    ppid = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
            elif line.startswith("VmRSS:"):
                try:
                    rss_kb = float(line.split()[1])
                except (IndexError, ValueError):
                    pass
        rss_by_pid[pid] = rss_kb / 1024.0
        if ppid is not None:
            children.setdefault(ppid, []).append(pid)

    if root_pid not in rss_by_pid:
        return 0.0
    total = 0.0
    stack = [root_pid]
    visited: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        total += rss_by_pid.get(cur, 0.0)
        stack.extend(children.get(cur, []))
    return total


def _linear_slope(samples: list[tuple[float, float]]) -> float:
    """Least-squares slope (y units per second) for leak detection."""
    n = len(samples)
    if n < 3:
        return 0.0
    mean_t = sum(t for t, _ in samples) / n
    mean_y = sum(y for _, y in samples) / n
    denom = sum((t - mean_t) ** 2 for t, _ in samples)
    if denom <= 1e-9:
        return 0.0
    num = sum((t - mean_t) * (y - mean_y) for t, y in samples)
    return num / denom


def _pgrp_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_process_group(proc: subprocess.Popen[str], grace_s: float = 5.0) -> None:
    pgid = proc.pid
    if proc.poll() is not None and not _pgrp_alive(pgid):
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except OSError:
        try:
            proc.terminate()
        except OSError:
            return
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        proc.poll()
        if proc.poll() is not None and not _pgrp_alive(pgid):
            return
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        pass


def run_command_leased(
    backend: HardwareBackend,
    cmd: list[str],
    *,
    num_gpus: int = 0,
    gpu_ids: list[int] | None = None,
    allow_busy: bool = False,
    timeout_s: float = 600.0,
    sample_interval_s: float = 5.0,
    clean_warp_cache: bool = False,
    disable_egl: bool = False,
    cwd: str | None = None,
    lease_dir: Path = DEFAULT_LEASE_DIR,
    max_output_chars: int = 2400,
) -> AgentResponse:
    timer = Timer()
    anomalies: list[dict[str, Any]] = []
    next_actions: list[str] = []

    if not cmd:
        return AgentResponse(
            command="run",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ENV_FAIL,
            elapsed_ms=timer.elapsed_ms,
            summary="No command provided after `--`.",
        )

    if num_gpus < 0:
        return AgentResponse(
            command="run",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ENV_FAIL,
            elapsed_ms=timer.elapsed_ms,
            summary=f"--gpus must be >= 0 (got {num_gpus}).",
        )

    leased_gpus: list[int] = []
    lease = GPULease(lease_dir=lease_dir)
    temp_warp_cache: Path | None = None

    try:
        if gpu_ids is not None or num_gpus > 0:
            live_gpus = backend.list_gpus()
            by_id = {g.index: g for g in live_gpus}
            if gpu_ids is not None:
                if not gpu_ids:
                    return AgentResponse(
                        command="run",
                        backend=backend.name,
                        status="fail",
                        exit_code=EXIT_ENV_FAIL,
                        elapsed_ms=timer.elapsed_ms,
                        summary="Explicit --gpu-ids must contain at least one GPU index.",
                    )
                if not live_gpus:
                    return AgentResponse(
                        command="run",
                        backend=backend.name,
                        status="fail",
                        exit_code=EXIT_ENV_FAIL,
                        elapsed_ms=timer.elapsed_ms,
                        summary=f"Cannot lease explicit GPU(s) {gpu_ids}: no GPUs detected on host.",
                    )
                missing = [gid for gid in gpu_ids if gid not in by_id]
                if missing:
                    return AgentResponse(
                        command="run",
                        backend=backend.name,
                        status="fail",
                        exit_code=EXIT_ENV_FAIL,
                        elapsed_ms=timer.elapsed_ms,
                        summary=f"Requested GPU id(s) not present on host: {missing}",
                    )
                if not allow_busy:
                    busy = [gid for gid in gpu_ids if not by_id[gid].is_idle]
                    if busy:
                        return AgentResponse(
                            command="run",
                            backend=backend.name,
                            status="fail",
                            exit_code=EXIT_ENV_FAIL,
                            elapsed_ms=timer.elapsed_ms,
                            summary=f"Requested GPU(s) are busy: {busy} (pass --allow-busy to override).",
                        )
                leased_gpus = lease.acquire(gpu_ids, count=len(gpu_ids), explicit=True, tag=" ".join(cmd[:3]))
            else:
                candidates = [g.index for g in live_gpus if (allow_busy or g.is_idle)]
                if len(candidates) < num_gpus:
                    return AgentResponse(
                        command="run",
                        backend=backend.name,
                        status="fail",
                        exit_code=EXIT_ENV_FAIL,
                        elapsed_ms=timer.elapsed_ms,
                        summary=f"Need {num_gpus} idle GPU(s), found only {len(candidates)}: {candidates}.",
                    )
                leased_gpus = lease.acquire(candidates, count=num_gpus, explicit=False, tag=" ".join(cmd[:3]))

        env = os.environ.copy()
        if leased_gpus:
            env[backend.visible_devices_env] = ",".join(str(g) for g in leased_gpus)
        if disable_egl:
            env["MUJOCO_GL"] = "disable"
        if clean_warp_cache:
            temp_warp_cache = Path(tempfile.mkdtemp(prefix="cngpu-warp-cache-"))
            env["WARP_CACHE_PATH"] = str(temp_warp_cache)

        rss_samples: list[tuple[float, float]] = []
        vram_samples: list[tuple[float, int]] = []
        stop_evt = threading.Event()
        t_start = time.monotonic()

        try:
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        except OSError as exc:
            return AgentResponse(
                command="run",
                backend=backend.name,
                status="fail",
                exit_code=EXIT_ERROR,
                elapsed_ms=timer.elapsed_ms,
                summary=f"Failed to launch command `{cmd[0]}`: {exc}",
            )

        def _monitor() -> None:
            while not stop_evt.is_set() and proc.poll() is None:
                dt = time.monotonic() - t_start
                rss = _read_tree_rss_mb(proc.pid)
                if rss > 0:
                    rss_samples.append((dt, rss))
                if leased_gpus:
                    live = backend.query_vram_used_mib()
                    used = sum(live.get(gid, 0) for gid in leased_gpus)
                    vram_samples.append((dt, used))
                stop_evt.wait(max(0.2, sample_interval_s))

        mon_thread = threading.Thread(target=_monitor, daemon=True)
        mon_thread.start()

        timed_out = False
        stdout, stderr = "", ""
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            _terminate_process_group(proc, grace_s=5.0)
            try:
                stdout, stderr = proc.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
                raw_out = exc.stdout or ""
                raw_err = exc.stderr or ""
                stdout = raw_out.decode("utf-8", errors="replace") if isinstance(raw_out, bytes) else raw_out
                stderr = raw_err.decode("utf-8", errors="replace") if isinstance(raw_err, bytes) else raw_err
        finally:
            stop_evt.set()
            mon_thread.join(timeout=2.0)
            _terminate_process_group(proc, grace_s=2.0)

        wall_s = time.monotonic() - t_start
        rc = EXIT_TIMEOUT if timed_out else (proc.returncode if proc.returncode is not None else 1)

        # Verify leased GPUs returned to idle state after process exit.
        vram_after: dict[int, int | None] = {}
        vram_clean_after: bool | None = True
        vram_unknown = False
        if leased_gpus:
            time.sleep(0.2)
            live_after = backend.query_vram_used_mib()
            for gid in leased_gpus:
                used = live_after.get(gid)
                vram_after[gid] = used
                if used is None:
                    vram_unknown = True
                elif used > 32:
                    vram_clean_after = False
            if vram_unknown and vram_clean_after is True:
                vram_clean_after = None

        peak_rss_mb = max((y for _, y in rss_samples), default=0.0)
        steady_rss = rss_samples[len(rss_samples) // 2 :] if len(rss_samples) >= 6 else rss_samples
        rss_slope = _linear_slope(steady_rss)
        peak_vram_mib = max((y for _, y in vram_samples), default=0)

        if timed_out:
            anomalies.append({
                "severity": "error",
                "code": "TIMEOUT_REAPED",
                "message": f"Command exceeded {timeout_s}s and process group was reaped (SIGTERM->SIGKILL).",
            })
            next_actions.append("If compiling MUSA/Warp kernels, run `cngpu kb match --query hang` (check mtgpu-early-inline-all / MUSA_USERQ).")
        if vram_clean_after is False:
            anomalies.append({
                "severity": "warn",
                "code": "VRAM_NOT_RECLAIMED",
                "message": f"Leased GPU VRAM remained >32 MiB after exit: {vram_after}.",
            })
        elif vram_clean_after is None:
            anomalies.append({
                "severity": "warn",
                "code": "VRAM_CHECK_UNAVAILABLE",
                "message": f"Post-run VRAM query missed leased GPU(s): {vram_after}.",
            })
        if wall_s >= 10.0 and len(steady_rss) >= 5 and rss_slope > 5.0:
            anomalies.append({
                "severity": "warn",
                "code": "HOST_RSS_GROWTH",
                "message": f"Sustained host RSS growth detected: +{rss_slope:.2f} MiB/s (peak {peak_rss_mb:.1f} MiB).",
                "kb_id": "S5000-SIM-001",
            })
            next_actions.append("If using Warp on MUSA 5.2, set wp.config.enable_mempools_at_init = False before wp.init().")

        status = "ok" if (rc == 0 and not anomalies) else ("warn" if rc == 0 else "fail")
        summary = (
            f"cmd exited {rc} in {wall_s:.2f}s "
            f"(gpus={leased_gpus or 'none'}, peak_vram={peak_vram_mib} MiB, peak_rss={peak_rss_mb:.1f} MiB)."
        )
        return AgentResponse(
            command="run",
            backend=backend.name,
            status=status,
            exit_code=rc,
            elapsed_ms=timer.elapsed_ms,
            summary=summary,
            facts={
                "cmd": cmd,
                "leased_gpus": leased_gpus,
                "timed_out": timed_out,
                "returncode": rc,
                "wall_s": round(wall_s, 3),
                "peak_vram_mib": peak_vram_mib,
                "vram_after_mib": vram_after,
                "vram_clean_after": vram_clean_after,
                "peak_rss_mb": round(peak_rss_mb, 2),
                "rss_slope_mb_per_s": round(rss_slope, 3),
                "samples_collected": len(rss_samples),
                "stdout_tail": truncate_text(stdout or "", max_output_chars),
                "stderr_tail": truncate_text(stderr or "", max_output_chars),
            },
            anomalies=anomalies,
            next_actions=next_actions,
        )
    except RuntimeError as exc:
        return AgentResponse(
            command="run",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ENV_FAIL,
            elapsed_ms=timer.elapsed_ms,
            summary=str(exc),
        )
    finally:
        lease.release()
        if temp_warp_cache is not None and temp_warp_cache.exists():
            shutil.rmtree(temp_warp_cache, ignore_errors=True)


def format_run_human(resp: AgentResponse) -> str:
    f = resp.facts
    lines = [
        f"[cngpu run] status={resp.status} rc={resp.exit_code} wall={f.get('wall_s', 0)}s "
        f"gpus={f.get('leased_gpus', [])} peak_vram={f.get('peak_vram_mib', 0)} MiB "
        f"peak_rss={f.get('peak_rss_mb', 0)} MiB (slope={f.get('rss_slope_mb_per_s', 0)} MiB/s)",
    ]
    if resp.anomalies:
        for a in resp.anomalies:
            lines.append(f"  ! [{a['severity'].upper()}] {a['code']}: {a['message']}")
    if f.get("stdout_tail"):
        lines.append("--- stdout (tail) ---")
        lines.append(f["stdout_tail"])
    if f.get("stderr_tail"):
        lines.append("--- stderr (tail) ---")
        lines.append(f["stderr_tail"])
    return "\n".join(lines)
