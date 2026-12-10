"""Canonical `cngpu-data` snapshot loader & cache updater (zero third-party deps).

Resolution order:
  1. `$CNGPU_DATA_DIR` (explicit override)
  2. `~/.cache/cngpu-kit/data` (updated via `cngpu data update`)
  3. Bundled offline snapshot `cngpu_kit/data_snapshot/` (always works offline)
"""
from __future__ import annotations

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from typing import Any
import urllib.error
import urllib.request

DEFAULT_DATA_REPO = "cngpu/cngpu-data"
BUNDLED_SNAPSHOT_DIR = Path(__file__).resolve().parent / "data_snapshot"
USER_CACHE_DIR = Path.home() / ".cache" / "cngpu-kit" / "data"


def normalize_card_id(card_id: str) -> str:
    return (card_id or "mtt-s5000").strip().lower().replace("_", "-")


def _is_valid_data_root(root: Path) -> bool:
    return (root / "cards" / "index.json").is_file()


def get_data_root() -> tuple[Path, str]:
    env_dir = os.environ.get("CNGPU_DATA_DIR", "").strip()
    if env_dir:
        p = Path(env_dir).expanduser()
        if _is_valid_data_root(p):
            return p, "env"
    if _is_valid_data_root(USER_CACHE_DIR):
        return USER_CACHE_DIR, "user-cache"
    return BUNDLED_SNAPSHOT_DIR, "bundled-snapshot"


def read_snapshot_meta(root: Path) -> dict[str, Any]:
    meta_path = root / "_snapshot.json"
    if meta_path.is_file():
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "source_repo": DEFAULT_DATA_REPO,
        "ref": "unknown",
        "commit": "unknown",
        "synced_at": None,
    }


def summarize_data_root(root: Path) -> dict[str, Any]:
    cards_dir = root / "cards"
    n_cards = 0
    if (cards_dir / "index.json").is_file():
        try:
            n_cards = len(json.loads((cards_dir / "index.json").read_text(encoding="utf-8")).get("cards", []))
        except Exception:
            pass
    n_errata = sum(
        len(json.loads(p.read_text(encoding="utf-8")).get("entries", []))
        for p in cards_dir.glob("*/errata.json")
    ) if cards_dir.is_dir() else 0
    n_caps = sum(
        len(json.loads(p.read_text(encoding="utf-8")).get("capabilities", []))
        for p in cards_dir.glob("*/capabilities.json")
    ) if cards_dir.is_dir() else 0
    n_guards = sum(
        len(json.loads(p.read_text(encoding="utf-8")).get("guards", []))
        for p in cards_dir.glob("*/guards.json")
    ) if cards_dir.is_dir() else 0
    bdir = root / "baselines"
    baselines = sorted(
        f"{p.parent.name}/{p.name}"
        for p in bdir.glob("*/*.json")
    ) if bdir.is_dir() else []
    return {
        "cards": n_cards,
        "errata": n_errata,
        "capabilities": n_caps,
        "guards": n_guards,
        "baselines": baselines,
    }


def load_card_record(card_id: str = "mtt-s5000") -> dict[str, Any]:
    root, _ = get_data_root()
    cid = normalize_card_id(card_id)
    cand = root / "cards" / f"{cid}.json"
    if not cand.is_file():
        cand = root / "cards" / "mtt-s5000.json"
    return json.loads(cand.read_text(encoding="utf-8"))


def load_card_subfile(card_id: str, filename: str) -> dict[str, Any] | None:
    root, _ = get_data_root()
    cid = normalize_card_id(card_id)
    cand = root / "cards" / cid / filename
    if cand.is_file():
        return json.loads(cand.read_text(encoding="utf-8"))
    return None


def find_baseline_path(card_id: str = "mtt-s5000") -> Path | None:
    root, _ = get_data_root()
    cid = normalize_card_id(card_id)
    bdir = root / "baselines" / cid
    if not bdir.is_dir():
        return None
    files = sorted(bdir.glob("*.json"))
    return files[-1] if files else None


def _detect_git_commit(src_dir: Path) -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=src_dir, stderr=subprocess.DEVNULL, text=True).strip()
        return out or None
    except Exception:
        return None


def sync_snapshot_from_dir(
    src_dir: Path,
    dst_dir: Path,
    *,
    ref: str = "main",
    commit: str | None = None,
    source_repo: str = DEFAULT_DATA_REPO,
) -> dict[str, Any]:
    """Copy `cards/` and `baselines/` from a cngpu-data checkout into `dst_dir` atomically."""
    src_dir = src_dir.resolve()
    if not _is_valid_data_root(src_dir):
        raise ValueError(f"Invalid cngpu-data directory (missing cards/index.json): {src_dir}")

    resolved_commit = commit or _detect_git_commit(src_dir) or "local"
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=".cngpu-data-sync-", dir=str(dst_dir.parent)))
    try:
        shutil.copytree(src_dir / "cards", tmp_dir / "cards")
        if (src_dir / "baselines").is_dir():
            shutil.copytree(src_dir / "baselines", tmp_dir / "baselines")
        meta = {
            "$comment": "Generated snapshot from cngpu/cngpu-data — DO NOT EDIT DIRECTLY. Submit data PRs to https://github.com/cngpu/cngpu-data.",
            "source_repo": source_repo,
            "ref": ref,
            "commit": resolved_commit,
            "short_commit": resolved_commit[:7] if len(resolved_commit) >= 7 else resolved_commit,
            "synced_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        (tmp_dir / "_snapshot.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        backup: Path | None = None
        if dst_dir.exists():
            backup = dst_dir.parent / f".{dst_dir.name}.old-{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup)
            dst_dir.rename(backup)
        try:
            tmp_dir.rename(dst_dir)
        except Exception:
            if backup and backup.exists() and not dst_dir.exists():
                backup.rename(dst_dir)
            raise
        if backup and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        return meta
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _resolve_remote_commit(repo: str, ref: str, timeout_s: float = 10.0) -> str | None:
    url = f"https://api.github.com/repos/{repo}/commits/{ref}"
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "cngpu-kit"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            sha = data.get("sha")
            return str(sha) if sha else None
    except Exception:
        return None


def update_data_cache(
    *,
    ref: str = "main",
    source: Path | None = None,
    target_dir: Path | None = None,
    repo: str = DEFAULT_DATA_REPO,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Update local cngpu-data cache from GitHub tarball (or local `--source` checkout)."""
    dst = (target_dir or USER_CACHE_DIR).expanduser().resolve()
    if source is not None:
        return sync_snapshot_from_dir(source, dst, ref=ref, source_repo=repo)

    commit = _resolve_remote_commit(repo, ref, timeout_s=min(timeout_s, 10.0))
    tar_url = f"https://codeload.github.com/{repo}/tar.gz/{ref}"
    req = urllib.request.Request(tar_url, headers={"User-Agent": "cngpu-kit"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()

    with tempfile.TemporaryDirectory(prefix="cngpu-data-dl-") as td:
        td_path = Path(td)
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            for member in tf.getmembers():
                # Reject path traversal or symlinks outside extraction root
                if member.issym() or member.islnk():
                    continue
                target = (td_path / member.name).resolve()
                if not str(target).startswith(str(td_path.resolve()) + os.sep) and target != td_path.resolve():
                    raise ValueError(f"Unsafe tar entry: {member.name}")
                tf.extract(member, td_path)
        roots = [p for p in td_path.iterdir() if p.is_dir() and _is_valid_data_root(p)]
        if not roots:
            raise ValueError(f"Downloaded archive from {tar_url} does not contain cards/index.json")
        return sync_snapshot_from_dir(roots[0], dst, ref=ref, commit=commit or ref, source_repo=repo)
