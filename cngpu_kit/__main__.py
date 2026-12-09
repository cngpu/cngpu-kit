"""Module entrypoint for `python3 -m cngpu_kit`."""
from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
