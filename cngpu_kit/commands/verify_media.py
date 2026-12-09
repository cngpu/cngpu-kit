"""`cngpu verify-media`: programmatic quality gate for headless renders & rollout videos."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any

from ..backends.base import HardwareBackend
from ..schema import EXIT_ERROR, EXIT_OK, AgentResponse, Timer

_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _probe_png_header(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    if len(data) < 33 or data[:8] != _PNG_SIG or data[12:16] != b"IHDR":
        return {"valid_header": False, "error": "Invalid PNG signature or IHDR chunk"}
    if b"IDAT" not in data or b"IEND" not in data[-16:]:
        return {"valid_header": False, "error": "Truncated PNG (missing IDAT or IEND chunk)"}
    width, height = struct.unpack(">II", data[16:24])
    return {"valid_header": True, "width": width, "height": height}


def _probe_image_pixels(path: Path) -> dict[str, Any]:
    try:
        from PIL import Image, ImageStat

        with Image.open(path) as im:
            rgb = im.convert("RGB")
            stat = ImageStat.Stat(rgb)
            mean_std = sum(stat.stddev) / max(len(stat.stddev), 1)
            return {
                "width": im.width,
                "height": im.height,
                "mode": im.mode,
                "pixel_std": round(mean_std, 3),
                "blank_or_constant": mean_std < 1.0,
            }
    except ImportError:
        return {}
    except Exception as exc:
        return {"decode_error": str(exc)}


def _probe_video_ffprobe(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {"ffprobe_available": False}
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_read_frames,duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    if proc.returncode != 0:
        return {"ffprobe_available": True, "error": proc.stderr.strip() or f"ffprobe rc={proc.returncode}"}
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        return {"ffprobe_available": True, "error": "No video stream found"}
    st = streams[0]
    frames_raw = st.get("nb_read_frames")
    frames = int(frames_raw) if frames_raw and str(frames_raw).isdigit() else None
    dur_raw = st.get("duration")
    dur = round(float(dur_raw), 3) if dur_raw not in (None, "N/A") else None
    return {
        "ffprobe_available": True,
        "codec": st.get("codec_name"),
        "pix_fmt": st.get("pix_fmt"),
        "width": st.get("width"),
        "height": st.get("height"),
        "r_frame_rate": st.get("r_frame_rate"),
        "frames": frames,
        "duration_s": dur,
    }


def _verify_single_file(path: Path, *, min_frames: int = 2, require_yuv420p: bool = True) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    anomalies: list[dict[str, Any]] = []
    if not path.is_file():
        anomalies.append({"severity": "error", "code": "MEDIA_NOT_FOUND", "path": str(path), "message": f"File not found: {path}"})
        return {"path": str(path), "exists": False}, anomalies

    size = path.stat().st_size
    ext = path.suffix.lower()
    entry: dict[str, Any] = {"path": str(path), "size_bytes": size, "ext": ext}
    if size == 0:
        anomalies.append({"severity": "error", "code": "MEDIA_EMPTY", "path": str(path), "message": "File is 0 bytes."})
        return entry, anomalies

    if ext == ".png":
        hdr = _probe_png_header(path)
        entry.update(hdr)
        if not hdr.get("valid_header"):
            anomalies.append({"severity": "error", "code": "INVALID_PNG", "path": str(path), "message": hdr.get("error", "Invalid PNG")})
        pix = _probe_image_pixels(path)
        entry.update(pix)
        if pix.get("decode_error"):
            anomalies.append({"severity": "error", "code": "IMAGE_DECODE_ERROR", "path": str(path), "message": pix["decode_error"]})
        elif pix.get("blank_or_constant"):
            anomalies.append({"severity": "error", "code": "BLANK_IMAGE", "path": str(path), "message": f"Constant/blank image (pixel_std={pix.get('pixel_std')})."})
    elif ext in _IMAGE_EXTS:
        pix = _probe_image_pixels(path)
        entry.update(pix)
        if pix.get("decode_error"):
            anomalies.append({"severity": "error", "code": "IMAGE_DECODE_ERROR", "path": str(path), "message": pix["decode_error"]})
        elif pix.get("blank_or_constant"):
            anomalies.append({"severity": "error", "code": "BLANK_IMAGE", "path": str(path), "message": f"Constant/blank image (pixel_std={pix.get('pixel_std')})."})
    elif ext in _VIDEO_EXTS or ext == ".gif":
        head = path.read_bytes()[:16]
        if ext == ".gif" and not head.startswith((b"GIF87a", b"GIF89a")):
            anomalies.append({"severity": "error", "code": "INVALID_GIF", "path": str(path), "message": "Invalid GIF magic header."})
            return entry, anomalies
        if ext == ".mp4" and (len(head) < 8 or head[4:8] != b"ftyp"):
            anomalies.append({"severity": "error", "code": "INVALID_MP4", "path": str(path), "message": "Invalid MP4 header (missing ftyp box)."})
            return entry, anomalies
        vp = _probe_video_ffprobe(path)
        entry.update(vp)
        if vp.get("error"):
            anomalies.append({"severity": "error", "code": "VIDEO_PROBE_ERROR", "path": str(path), "message": vp["error"]})
        elif not vp.get("ffprobe_available"):
            anomalies.append({"severity": "warn", "code": "FFPROBE_MISSING", "path": str(path), "message": "ffprobe not installed; verified non-zero file size only."})
        else:
            frames = vp.get("frames")
            if frames is not None and frames < min_frames:
                anomalies.append({"severity": "error", "code": "TOO_FEW_FRAMES", "path": str(path), "message": f"Only {frames} frame(s) (< {min_frames})."})
            if ext == ".mp4" and require_yuv420p and vp.get("pix_fmt") != "yuv420p":
                anomalies.append({
                    "severity": "warn",
                    "code": "NON_YUV420P_MP4",
                    "path": str(path),
                    "message": f"MP4 pixel format is {vp.get('pix_fmt')} (browsers/blog players require yuv420p).",
                })
    else:
        anomalies.append({"severity": "warn", "code": "UNSUPPORTED_MEDIA_EXT", "path": str(path), "message": f"Extension {ext} checked for non-zero size only."})

    return entry, anomalies


def run_verify_media(
    backend: HardwareBackend,
    paths: list[str],
    *,
    min_frames: int = 2,
    require_yuv420p: bool = True,
) -> AgentResponse:
    timer = Timer()
    results: list[dict[str, Any]] = []
    anomalies: list[dict[str, Any]] = []
    for raw in paths:
        entry, file_anoms = _verify_single_file(Path(raw), min_frames=min_frames, require_yuv420p=require_yuv420p)
        results.append(entry)
        anomalies.extend(file_anoms)

    has_error = any(a["severity"] == "error" for a in anomalies)
    has_warn = any(a["severity"] == "warn" for a in anomalies)
    status = "fail" if has_error else ("warn" if has_warn else "ok")
    exit_code = EXIT_ERROR if has_error else EXIT_OK
    summary = f"Verified {len(results)} media file(s): status={status}, {len(anomalies)} finding(s)."
    return AgentResponse(
        command="verify-media",
        backend=backend.name,
        status=status,
        exit_code=exit_code,
        elapsed_ms=timer.elapsed_ms,
        summary=summary,
        facts={"files": results},
        anomalies=anomalies,
    )


def format_verify_media_human(resp: AgentResponse) -> str:
    lines = [f"[cngpu verify-media] {resp.summary}"]
    for item in resp.facts.get("files", []):
        dims = f"{item['width']}x{item['height']}" if item.get("width") and item.get("height") else "?"
        extra = f"codec={item.get('codec')} pix={item.get('pix_fmt')} frames={item.get('frames')}" if item.get("codec") else f"std={item.get('pixel_std', '?')}"
        lines.append(f"  - {item['path']} ({item.get('size_bytes', 0)} B, {dims}, {extra})")
    for a in resp.anomalies:
        lines.append(f"  [{a['severity'].upper()}] {a['code']} ({a.get('path', '')}): {a['message']}")
    return "\n".join(lines)
