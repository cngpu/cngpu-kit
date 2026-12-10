"""`cngpu data`: inspect and update the synced `cngpu/cngpu-data` knowledge snapshot."""
from __future__ import annotations

from pathlib import Path

from ..backends.base import HardwareBackend
from ..data_store import (
    BUNDLED_SNAPSHOT_DIR,
    DEFAULT_DATA_REPO,
    USER_CACHE_DIR,
    get_data_root,
    read_snapshot_meta,
    summarize_data_root,
    update_data_cache,
)
from ..schema import EXIT_ERROR, EXIT_OK, AgentResponse, Timer


def run_data_status(backend: HardwareBackend) -> AgentResponse:
    timer = Timer()
    active_root, source_kind = get_data_root()
    active_meta = read_snapshot_meta(active_root)
    active_counts = summarize_data_root(active_root)
    bundled_meta = read_snapshot_meta(BUNDLED_SNAPSHOT_DIR)
    cache_present = (USER_CACHE_DIR / "cards" / "index.json").is_file()

    return AgentResponse(
        command="data status",
        backend=backend.name,
        status="ok",
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=(
            f"Active cngpu-data ({source_kind}): {active_meta.get('source_repo', DEFAULT_DATA_REPO)}"
            f"@{active_meta.get('short_commit') or active_meta.get('commit', 'unknown')} "
            f"(ref={active_meta.get('ref', 'unknown')}, {active_counts['cards']} cards, "
            f"{active_counts['errata']} errata, {active_counts['capabilities']} caps, "
            f"{active_counts['guards']} guards)."
        ),
        facts={
            "active_source": source_kind,
            "active_path": str(active_root),
            "source_repo": active_meta.get("source_repo", DEFAULT_DATA_REPO),
            "ref": active_meta.get("ref"),
            "commit": active_meta.get("commit"),
            "short_commit": active_meta.get("short_commit"),
            "synced_at": active_meta.get("synced_at"),
            "counts": active_counts,
            "user_cache_path": str(USER_CACHE_DIR),
            "user_cache_present": cache_present,
            "bundled_snapshot": {
                "path": str(BUNDLED_SNAPSHOT_DIR),
                "ref": bundled_meta.get("ref"),
                "commit": bundled_meta.get("commit"),
                "short_commit": bundled_meta.get("short_commit"),
                "synced_at": bundled_meta.get("synced_at"),
            },
        },
        next_actions=[
            "Run `cngpu data update --json` to pull the latest cngpu/cngpu-data snapshot into user cache.",
            "Submit errata, card, capability, or baseline PRs directly to https://github.com/cngpu/cngpu-data.",
        ],
    )


def run_data_update(
    backend: HardwareBackend,
    *,
    ref: str = "main",
    source: Path | None = None,
    target_dir: Path | None = None,
) -> AgentResponse:
    timer = Timer()
    try:
        meta = update_data_cache(ref=ref, source=source, target_dir=target_dir)
    except Exception as exc:
        return AgentResponse(
            command="data update",
            backend=backend.name,
            status="fail",
            exit_code=EXIT_ERROR,
            elapsed_ms=timer.elapsed_ms,
            summary=f"Failed to update cngpu-data (ref={ref}): {exc}",
        )
    dst = (target_dir or USER_CACHE_DIR).expanduser().resolve()
    counts = summarize_data_root(dst)
    return AgentResponse(
        command="data update",
        backend=backend.name,
        status="ok",
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=(
            f"Updated cngpu-data cache to {meta.get('source_repo', DEFAULT_DATA_REPO)}"
            f"@{meta.get('short_commit') or meta.get('commit')} (ref={meta.get('ref')}, "
            f"{counts['cards']} cards, {counts['errata']} errata, {counts['capabilities']} caps)."
        ),
        facts={
            "target_path": str(dst),
            "meta": meta,
            "counts": counts,
        },
    )


def format_data_human(resp: AgentResponse) -> str:
    f = resp.facts
    lines = [f"[cngpu {resp.command}] {resp.summary}"]
    if "active_source" in f:
        lines.extend([
            f"  Source  : {f['active_source']} ({f['active_path']})",
            f"  Origin  : {f['source_repo']} @ {f['commit']} (ref={f['ref']}, synced={f['synced_at']})",
            f"  Bundled : {f['bundled_snapshot']['short_commit']} ({f['bundled_snapshot']['path']})",
        ])
    elif "meta" in f:
        m = f["meta"]
        lines.append(f"  Updated : {f['target_path']} -> {m.get('source_repo')}@{m.get('commit')} (ref={m.get('ref')})")
    return "\n".join(lines)
