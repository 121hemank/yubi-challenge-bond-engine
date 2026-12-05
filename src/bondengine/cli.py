"""Command-line interface for pricing, risk, batch runs, and demo (implemented in Phase 6)."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Entry point for the bondengine CLI."""
    _ = argv if argv is not None else sys.argv[1:]
    print("bondengine CLI will be implemented in Phase 6.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
