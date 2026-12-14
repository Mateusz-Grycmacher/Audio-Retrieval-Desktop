"""`uv run --group dataset python -m tools.dataset build --sources DIR --out DIR [LECTURE …]`."""

from __future__ import annotations

import argparse
from pathlib import Path

from tools.dataset.build import build


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m tools.dataset")
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build", help="build the lectures into a new folder")
    make.add_argument("lectures", nargs="*", help="names from lectures/ (default: all)")
    make.add_argument("--sources", type=Path, required=True, help="voices and clips")
    make.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.lectures, args.sources, args.out)


if __name__ == "__main__":
    main()
