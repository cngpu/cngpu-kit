"""Pure-stdlib `cngpu.yaml` manifest parser and dynamic ecosystem discovery."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

_KNOWN_PYTHON_PACKAGES = (
    ("s5000-infra", "s5000_opt"),
    ("s5000-sim-lab", "sim_integration"),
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

    Supports top-level keys, nested 1-level maps, inline `[a, b]` lists, and
    indented `- item` lists. Zero external PyYAML dependency.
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

        # Nested block (list or dict)
        i += 1
        if i >= n or lines[i][0] <= indent:
            root[key] = None
            continue
        child_indent = lines[i][0]
        if lines[i][1].startswith("- "):
            items: list[Any] = []
            while i < n and lines[i][0] >= child_indent:
                if lines[i][0] == child_indent and lines[i][1].startswith("- "):
                    items.append(_parse_scalar(lines[i][1][2:]))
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
                # Also inspect immediate subdirectories (1 level deep) for workspace roots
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

    # Current working directory (direct file only, avoid scanning unrelated trees)
    for fname in ("cngpu.yaml", "cngpu.yml"):
        cwd_mf = Path.cwd() / fname
        if cwd_mf.is_file():
            _add_path(cwd_mf)

    # Installed ecosystem Python packages (e.g. editable s5000_opt / sim_integration)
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
    """Aggregate discovered `cngpu.yaml` manifests on top of the built-in catalog."""
    pkg_by_name = dict(_KNOWN_PYTHON_PACKAGES)
    merged: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for proj in builtin_catalog.get("projects", []):
        name = str(proj.get("name", ""))
        if not name:
            continue
        entry = dict(proj)
        py_pkg = pkg_by_name.get(name)
        entry["source"] = "builtin"
        entry["installed"] = _is_pkg_installed(py_pkg)
        if name == "s5000-infra":
            entry.setdefault("unlocks_commands", ["doctor (s5000_opt)", "profile (s5000_opt)", "opt status|check|enable|graph-budget"])
        elif name == "s5000-sim-lab":
            entry.setdefault("unlocks_commands", ["inspect-elf (warp cache)", "verify-media (rollout videos)"])
        merged[name] = entry
        order.append(name)

    manifests = discover_manifests(extra_paths=extra_paths)
    manifest_paths: list[str] = []
    for mf in manifests:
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
