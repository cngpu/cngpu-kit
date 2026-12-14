"""`cngpu kb` & `cngpu catalog`: searchable S5000 6-repo Errata KB and ecosystem catalog."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from ..backends.base import HardwareBackend
from ..data_store import load_card_record, load_card_subfile, normalize_card_id
from ..manifests import build_dynamic_catalog
from ..schema import EXIT_ERROR, EXIT_OK, AgentResponse, Timer


def load_errata(card_id: str = "mtt_s5000") -> list[dict[str, Any]]:
    data = load_card_subfile(card_id, "errata.json")
    if data is None:
        return []
    return list(data.get("entries", []))


def load_catalog(card_id: str = "mtt_s5000") -> dict[str, Any]:
    """Build catalog view directly from unified `cngpu-data` `cards/<card-id>.json`."""
    rec = load_card_record(card_id)
    cid = str(rec.get("id") or normalize_card_id(card_id))
    return {
        "card": {
            "id": cid,
            "vendor": rec.get("vendorEn") or rec.get("vendor", ""),
            "vendor_zh": rec.get("vendor", ""),
            "model": rec.get("model", ""),
            "arch": rec.get("arch", ""),
        },
        "portal": f"https://cngpu.org/#{cid}",
        "projects": list(rec.get("projects") or []),
        "upstream": list(rec.get("upstream") or []),
    }


def load_capabilities(card_id: str = "mtt_s5000") -> list[dict[str, Any]]:
    data = load_card_subfile(card_id, "capabilities.json")
    if data is None:
        return []
    return list(data.get("capabilities", []))


def match_errata(
    query: str = "",
    *,
    tag: str | None = None,
    arch: str | None = None,
    card_id: str = "mtt_s5000",
    limit: int = 8,
) -> list[dict[str, Any]]:
    entries = load_errata(card_id=card_id)
    q_low = query.strip().lower()
    q_tokens = [tok for tok in re.split(r"[^a-z0-9_.\-/+]+", q_low) if len(tok) >= 2]
    scored: list[tuple[int, dict[str, Any]]] = []

    for entry in entries:
        if arch and entry.get("arch", "").lower() != arch.lower():
            continue
        entry_tags = [t.lower() for t in entry.get("tags", [])]
        if tag and tag.lower() not in entry_tags:
            continue

        score = 0
        if not q_low:
            score = 1
        else:
            # 1. Exact regex symptom match gets highest priority
            for pat in entry.get("symptom_patterns", []):
                try:
                    if re.search(pat, query, re.IGNORECASE):
                        score += 12
                except re.error:
                    if pat.lower() in q_low:
                        score += 8
            # 2. Substring match on id/title/tags/fix
            haystack = " ".join([
                entry.get("id", ""),
                entry.get("title", ""),
                " ".join(entry.get("tags", [])),
                entry.get("root_cause", ""),
                entry.get("fix", ""),
                entry.get("source_repo", ""),
            ]).lower()
            if q_low in haystack:
                score += 6
            for tok in q_tokens:
                if tok in haystack:
                    score += 2
        if score > 0:
            scored.append((score, entry))

    scored.sort(key=lambda pair: (-pair[0], pair[1].get("id", "")))
    return [{**item, "match_score": sc} for sc, item in scored[:limit]]


def run_kb_list(backend: HardwareBackend, tag: str | None = None) -> AgentResponse:
    timer = Timer()
    card_id = getattr(backend, "card_id", "mtt_s5000")
    entries = match_errata("", tag=tag, card_id=card_id, limit=100)
    compact = [
        {
            "id": e["id"],
            "title": e["title"],
            "tags": e["tags"],
            "source_repo": e["source_repo"],
        }
        for e in entries
    ]
    return AgentResponse(
        command="kb list",
        backend=backend.name,
        status="ok",
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=f"{len(compact)} verified {card_id} errata/recipe entries available.",
        facts={"card": card_id.replace("_", "-"), "count": len(compact), "entries": compact},
    )


def run_kb_show(backend: HardwareBackend, kb_id: str) -> AgentResponse:
    timer = Timer()
    card_id = getattr(backend, "card_id", "mtt_s5000")
    target = kb_id.strip().upper()
    for e in load_errata(card_id=card_id):
        if e["id"].upper() == target:
            return AgentResponse(
                command="kb show",
                backend=backend.name,
                status="ok",
                exit_code=EXIT_OK,
                elapsed_ms=timer.elapsed_ms,
                summary=f"{e['id']}: {e['title']}",
                facts={"entry": e},
            )
    return AgentResponse(
        command="kb show",
        backend=backend.name,
        status="fail",
        exit_code=EXIT_ERROR,
        elapsed_ms=timer.elapsed_ms,
        summary=f"Unknown KB entry id: {kb_id} (card={card_id})",
    )


def run_kb_match(
    backend: HardwareBackend,
    *,
    query: str = "",
    stderr_file: Path | None = None,
    tag: str | None = None,
    limit: int = 5,
) -> AgentResponse:
    timer = Timer()
    card_id = getattr(backend, "card_id", "mtt_s5000")
    text = query
    if stderr_file is not None:
        if not stderr_file.is_file():
            return AgentResponse(
                command="kb match",
                backend=backend.name,
                status="fail",
                exit_code=EXIT_ERROR,
                elapsed_ms=timer.elapsed_ms,
                summary=f"stderr file not found: {stderr_file}",
            )
        file_text = stderr_file.read_text(encoding="utf-8", errors="ignore")[-16000:]
        text = (text + "\n" + file_text).strip()

    matches = match_errata(text, tag=tag, card_id=card_id, limit=limit)
    next_actions = [f"[{m['id']}] {m['fix']}" for m in matches[:3]]
    return AgentResponse(
        command="kb match",
        backend=backend.name,
        status="ok",
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=f"Matched {len(matches)} verified {card_id} KB entry(ies).",
        facts={"card": card_id.replace("_", "-"), "query_preview": text[:160], "count": len(matches), "matches": matches},
        next_actions=next_actions,
    )


def run_catalog(
    backend: HardwareBackend,
    *,
    scope: str | None = None,
    framework: str | None = None,
    manifest_dirs: list[Path] | None = None,
) -> AgentResponse:
    timer = Timer()
    card_id = getattr(backend, "card_id", "mtt_s5000")
    cat = build_dynamic_catalog(load_catalog(card_id=card_id), extra_paths=manifest_dirs)
    projects = list(cat.get("projects", []))
    if scope:
        s_low = scope.lower()
        projects = [p for p in projects if any(s_low in sc.lower() for sc in p.get("scope", []))]
    if framework:
        f_low = framework.lower()
        projects = [p for p in projects if any(f_low in fw.lower() for fw in p.get("frameworks", []))]
    n_manifests = len(cat.get("manifests_loaded", []))
    n_verified = sum(1 for p in projects if p.get("status") == "verified")
    n_wip = sum(1 for p in projects if p.get("status") == "wip")
    status_note = f"{n_verified} verified, {n_wip} wip" if n_wip else f"{n_verified} verified"
    return AgentResponse(
        command="catalog",
        backend=backend.name,
        status="ok",
        exit_code=EXIT_OK,
        elapsed_ms=timer.elapsed_ms,
        summary=f"{len(projects)} {card_id} ecosystem repo(s) matched ({status_note}; {n_manifests} live cngpu.yaml manifest(s) loaded).",
        facts={
            "card": cat.get("card"),
            "portal": cat.get("portal"),
            "manifests_loaded": cat.get("manifests_loaded", []),
            "projects": projects,
            "upstream": cat.get("upstream", []),
        },
    )


def format_kb_human(resp: AgentResponse) -> str:
    f = resp.facts
    lines = [f"[cngpu {resp.command}] {resp.summary}"]
    if "entry" in f:
        e = f["entry"]
        lines.extend([
            f"ID         : {e['id']}",
            f"Title      : {e['title']}",
            f"Source     : {e['source_repo']}",
            f"Tags       : {', '.join(e.get('tags', []))}",
            f"Root cause : {e['root_cause']}",
            f"Fix        : {e['fix']}",
            f"Evidence   : {e['evidence']}",
        ])
    elif "matches" in f:
        for m in f["matches"]:
            lines.append(f"  * [{m['id']}] (score={m['match_score']}) {m['title']} [{m['source_repo']}]")
            lines.append(f"      Fix: {m['fix']}")
    elif "entries" in f:
        for e in f["entries"]:
            lines.append(f"  - {e['id']:<16} {e['title']} ({e['source_repo']})")
    elif "projects" in f:
        for p in f["projects"]:
            tag = f"[{p.get('source', 'builtin')}, {'installed' if p.get('installed') else 'not-installed'}]"
            lines.append(f"  - {p['name']:<16} {tag} {p['repo']}")
            lines.append(f"      {p['summary']}")
            lines.append(f"      Frameworks: {', '.join(p.get('frameworks', []))}")
            if p.get("unlocks_commands"):
                lines.append(f"      Unlocks   : {'; '.join(p['unlocks_commands'])}")
    return "\n".join(lines)
