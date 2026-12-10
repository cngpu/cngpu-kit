"""Pure-stdlib `cngpu.yaml` manifest parser and dynamic per-card capability/catalog discovery."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

_KNOWN_PYTHON_PACKAGES = (
    ("s5000-infra", "s5000_opt"),
    ("s5000-sim-lab", "sim_integration"),
    ("zw810e-infra", "ppu_opt"),
    ("s4000-infra", "s4000_opt"),
    ("cycles_musa", "cycles_musa"),
    ("commx_musa", "commx_musa"),
    ("deepinfer_musa", "deepinfer_musa"),
    ("specserve_musa", "specserve_musa"),
)


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    try:
        return int(s)
    except ValueError:
        return s


def parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse structured `cngpu.yaml` manifests using only Python stdlib.

    Supports top-level keys, nested maps, inline `[a, b]` lists, indented `- item`
    string lists, and indented lists of flat maps (used by `provides:`).
    Zero external PyYAML dependency.
    """
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        lines.append((indent, stripped))

    root: dict[str, Any] = {}
    i = 0
    n = len(lines)

    while i < n:
        indent, content = lines[i]
        if indent != 0 or ":" not in content:
            i += 1
            continue
        key, rest = content.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        if rest:
            root[key] = _parse_scalar(rest)
            i += 1
            continue

        i += 1
        if i >= n or lines[i][0] <= indent:
            root[key] = None
            continue
        child_indent = lines[i][0]
        if lines[i][1].startswith("- "):
            items: list[Any] = []
            while i < n and lines[i][0] >= child_indent:
                cur_ind, cur_txt = lines[i]
                if cur_ind == child_indent and cur_txt.startswith("- "):
                    after_dash = cur_txt[2:].strip()
                    # Check if list item is a map (`- id: foo` followed by indented `k: v`)
                    is_map_item = (
                        ":" in after_dash
                        and not after_dash.startswith(("http://", "https://", '"', "'"))
                        and (
                            (i + 1 < n and lines[i + 1][0] > child_indent)
                            or after_dash.split(":", 1)[0].strip().isidentifier()
                        )
                    )
                    if is_map_item:
                        item_map: dict[str, Any] = {}
                        mk, mv = after_dash.split(":", 1)
                        item_map[mk.strip()] = _parse_scalar(mv)
                        i += 1
                        while i < n and lines[i][0] > child_indent:
                            f_ind, f_txt = lines[i]
                            if ":" in f_txt:
                                fk, fv = f_txt.split(":", 1)
                                fk, fv = fk.strip(), fv.strip()
                                if fv:
                                    item_map[fk] = _parse_scalar(fv)
                                    i += 1
                                else:
                                    i += 1
                                    nested: list[Any] = []
                                    while i < n and lines[i][0] > f_ind:
                                        if lines[i][1].startswith("- "):
                                            nested.append(_parse_scalar(lines[i][1][2:]))
                                        i += 1
                                    item_map[fk] = nested
                            else:
                                i += 1
                        items.append(item_map)
                    else:
                        items.append(_parse_scalar(after_dash))
                        i += 1
                else:
                    i += 1
            root[key] = items
        else:
            submap: dict[str, Any] = {}
            while i < n and lines[i][0] >= child_indent:
                cur_ind, cur_txt = lines[i]
                if cur_ind == child_indent and ":" in cur_txt:
                    sk, sr = cur_txt.split(":", 1)
                    sk = sk.strip()
                    sr = sr.strip()
                    if sr:
                        submap[sk] = _parse_scalar(sr)
                        i += 1
                    else:
                        i += 1
                        sub_items: list[Any] = []
                        while i < n and lines[i][0] > child_indent:
                            if lines[i][1].startswith("- "):
                                sub_items.append(_parse_scalar(lines[i][1][2:]))
                            i += 1
                        submap[sk] = sub_items
                else:
                    i += 1
            root[key] = submap
    return root


def _collect_manifest_files(extra_paths: list[Path] | None = None) -> list[Path]:
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add_path(p: Path) -> None:
        try:
            if p.is_file() and p.name in ("cngpu.yaml", "cngpu.yml"):
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    candidates.append(rp)
            elif p.is_dir():
                for fname in ("cngpu.yaml", "cngpu.yml"):
                    direct = p / fname
                    if direct.is_file():
                        rp = direct.resolve()
                        if rp not in seen:
                            seen.add(rp)
                            candidates.append(rp)
                for child in sorted(p.iterdir()):
                    if child.is_dir():
                        for fname in ("cngpu.yaml", "cngpu.yml"):
                            mf = child / fname
                            if mf.is_file():
                                rp = mf.resolve()
                                if rp not in seen:
                                    seen.add(rp)
                                    candidates.append(rp)
        except OSError:
            pass

    for p in extra_paths or []:
        _add_path(p)

    env_paths = os.environ.get("CNGPU_MANIFEST_PATHS", "")
    for raw in env_paths.split(os.pathsep):
        raw = raw.strip()
        if raw:
            _add_path(Path(raw).expanduser())

    for fname in ("cngpu.yaml", "cngpu.yml"):
        cwd_mf = Path.cwd() / fname
        if cwd_mf.is_file():
            _add_path(cwd_mf)

    for _repo_name, pkg_name in _KNOWN_PYTHON_PACKAGES:
        try:
            spec = importlib.util.find_spec(pkg_name)
        except Exception:
            spec = None
        if spec is None or not spec.origin:
            continue
        pkg_dir = Path(spec.origin).resolve().parent
        for base in (pkg_dir, pkg_dir.parent):
            for fname in ("cngpu.yaml", "cngpu.yml"):
                mf = base / fname
                if mf.is_file():
                    _add_path(mf)

    return candidates


def discover_manifests(extra_paths: list[Path] | None = None) -> list[dict[str, Any]]:
    """Discover and parse all reachable `cngpu.yaml` manifests."""
    out: list[dict[str, Any]] = []
    for path in _collect_manifest_files(extra_paths):
        try:
            parsed = parse_simple_yaml(path.read_text(encoding="utf-8"))
        except OSError:
            continue
        if not isinstance(parsed, dict) or not parsed.get("name"):
            continue
        parsed["manifest_path"] = str(path)
        out.append(parsed)
    return out


def _is_pkg_installed(pkg_name: str | None) -> bool:
    if not pkg_name:
        return False
    try:
        return importlib.util.find_spec(pkg_name) is not None
    except Exception:
        return False


def build_dynamic_catalog(
    builtin_catalog: dict[str, Any],
    *,
    extra_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Aggregate discovered `cngpu.yaml` manifests on top of the built-in per-card catalog."""
    pkg_by_name = dict(_KNOWN_PYTHON_PACKAGES)
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    target_card = ""
    if isinstance(builtin_catalog.get("card"), dict):
        target_card = str(builtin_catalog["card"].get("id", "")).strip().lower().replace("_", "-")

    for proj in builtin_catalog.get("projects", []):
        name = str(proj.get("name", ""))
        if not name:
            continue
        entry = dict(proj)
        py_pkg = pkg_by_name.get(name)
        entry["source"] = "builtin"
        entry["installed"] = _is_pkg_installed(py_pkg)
        if name == "s5000-infra":
            entry.setdefault("unlocks_commands", ["doctor (s5000_opt)", "profile (s5000_opt)", "opt status|check|enable|graph-budget", "cap (9 kernels + s5000_opt)"])
        elif name == "s5000-sim-lab":
            entry.setdefault("unlocks_commands", ["inspect-elf (warp cache)", "verify-media (rollout videos)", "cap (warp wheel, MusaBatchCamera, Replicator)"])
        elif name == "zw810e-infra":
            entry.setdefault("unlocks_commands", ["doctor (ppu_opt)", "selftest (6 PPU probes)", "fix (Mooncake Barex patches)", "cap (7 tracks + ppu_opt)"])
        merged[name] = entry
        order.append(name)

    manifests = discover_manifests(extra_paths=extra_paths)
    manifest_paths: list[str] = []
    for mf in manifests:
        mf_card = str(mf.get("hardware", "")).strip().lower().replace("_", "-")
        if target_card and mf_card and mf_card != target_card:
            continue
        name = str(mf["name"])
        manifest_paths.append(str(mf["manifest_path"]))
        caps = mf.get("capabilities") if isinstance(mf.get("capabilities"), dict) else {}
        py_pkg = caps.get("python_package") or pkg_by_name.get(name)
        base = dict(merged.get(name, {}))
        base.update({
            "name": name,
            "repo": mf.get("repo", base.get("repo", "")),
            "status": mf.get("status", base.get("status", "verified")),
            "summary": mf.get("summary", base.get("summary", "")),
            "scope": mf.get("scope", base.get("scope", [])),
            "frameworks": mf.get("frameworks", base.get("frameworks", [])),
            "source": "manifest",
            "manifest_path": mf["manifest_path"],
            "installed": _is_pkg_installed(py_pkg),
            "capabilities": caps,
        })
        if caps.get("unlocks_commands"):
            base["unlocks_commands"] = caps["unlocks_commands"]
        if isinstance(mf.get("provides"), list):
            base["provides_count"] = len(mf["provides"])
        merged[name] = base
        if name not in order:
            order.append(name)

    return {
        "card": builtin_catalog.get("card"),
        "portal": builtin_catalog.get("portal"),
        "manifests_loaded": manifest_paths,
        "projects": [merged[name] for name in order],
        "upstream": builtin_catalog.get("upstream", []),
    }


def build_dynamic_capabilities(
    builtin_caps: list[dict[str, Any]],
    *,
    card_id: str = "mtt-s5000",
    extra_paths: list[Path] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Merge `provides:` entries from discovered `cngpu.yaml` manifests onto built-in card capabilities."""
    norm_card = card_id.strip().lower().replace("_", "-")
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for item in builtin_caps:
        cid = str(item.get("id", ""))
        if not cid:
            continue
        rec = dict(item)
        rec.setdefault("source", "builtin")
        rec.setdefault("card", norm_card)
        merged[cid] = rec
        order.append(cid)

    manifest_paths: list[str] = []
    for mf in discover_manifests(extra_paths=extra_paths):
        mf_card = str(mf.get("hardware", norm_card)).strip().lower().replace("_", "-")
        if mf_card and norm_card and mf_card != norm_card:
            continue
        provides = mf.get("provides")
        if not isinstance(provides, list):
            continue
        mf_path = str(mf["manifest_path"])
        repo_root = str(Path(mf_path).resolve().parent)
        repo_slug = str(mf.get("repo", "")).replace("https://github.com/", "").rstrip("/") or str(mf.get("name", ""))
        manifest_paths.append(mf_path)
        for p in provides:
            if not isinstance(p, dict) or not p.get("id"):
                continue
            cid = str(p["id"])
            rec = dict(merged.get(cid, {}))
            rec.update({k: v for k, v in p.items() if v is not None})
            rec["id"] = cid
            rec["card"] = mf_card
            title = rec.get("title") or rec.get("name") or cid
            rec["title"] = str(title)
            rec["name"] = str(title)
            rec.setdefault("kind", "stack")
            rec.setdefault("type", "manifest-capability")
            rec.setdefault("source_repo", repo_slug)
            rec["source"] = "manifest"
            rec["manifest_path"] = mf_path
            rec["local_repo_root"] = repo_root
            merged[cid] = rec
            if cid not in order:
                order.append(cid)

    return [merged[cid] for cid in order], manifest_paths
