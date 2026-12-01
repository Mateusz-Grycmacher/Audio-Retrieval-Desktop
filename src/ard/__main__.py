"""Application entry point: GUI (default) and the development CLI (LLD §1).

Spawn-safe (HLD §8.4): the start method is forced to ``spawn`` on every OS and
``freeze_support()`` is called for PyInstaller. The app never touches the network
(HLD R3), so the Hugging Face hub is put into offline mode before anything imports it.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys

COMMANDS = ("gui", "ingest", "search", "export", "import")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ard", description="Audio Retrieval Desktop")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("gui", help="start the GUI (default)")
    sub.add_parser("ingest", help="index recordings (development CLI)")
    sub.add_parser("search", help="search the index (development CLI)")
    sub.add_parser("export", help="export the database")
    sub.add_parser("import", help="import a database")
    return parser


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    multiprocessing.set_start_method("spawn", force=True)
    os.environ["HF_HUB_OFFLINE"] = "1"

    args = _parser().parse_args(argv)
    command = args.command or "gui"
    print(f"ard {command}: not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
