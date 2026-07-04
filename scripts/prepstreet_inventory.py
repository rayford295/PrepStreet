"""Compatibility wrapper for running the PrepStreet CLI from scripts/."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prepstreet.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
