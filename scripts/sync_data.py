#!/usr/bin/env python3
"""Refresh the bundled offline `cngpu_kit/data_snapshot/` from `cngpu/cngpu-data`."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cngpu_kit.data_store import BUNDLED_SNAPSHOT_DIR, update_data_cache


def main() -> int:
    ap = argparse.ArgumentParser(description="Sync bundled cngpu_kit/data_snapshot from cngpu/cngpu-data.")
    ap.add_argument("--ref", default="main", help="Git ref/tag/SHA in cngpu/cngpu-data (default: main)")
    ap.add_argument("--source", type=Path, default=None, help="Optional local cngpu-data checkout path")
    args = ap.parse_args()
    meta = update_data_cache(ref=args.ref, source=args.source, target_dir=BUNDLED_SNAPSHOT_DIR)
    print(f"Synced {BUNDLED_SNAPSHOT_DIR} from {meta['source_repo']}@{meta['commit']} (ref={meta['ref']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
