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

from ard.cli.args import add_commands


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("ard")
    except PackageNotFoundError:  # no distribution metadata: never block the other commands
        return "0.0.0+unknown"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ard", description="Audio Retrieval Desktop")
    parser.add_argument("--version", action="version", version=f"ard {_version()}")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("gui", help="start the GUI (default)")
    add_commands(sub)
    sub.add_parser("search", help="search the index (development CLI)")
    sub.add_parser("export", help="export the database")
    sub.add_parser("import", help="import a database")
    sub.add_parser("selftest", help="check that this build can run its components")
    return parser


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    multiprocessing.set_start_method("spawn", force=True)
    os.environ["HF_HUB_OFFLINE"] = "1"

    args = _parser().parse_args(argv)
    command = args.command or "gui"
    if command == "selftest":
        from ard import selftest

        return selftest.main([])
    if command == "gui":
        from ard.ui.main_window import run_gui

        return run_gui(_version())
    if command in ("ingest", "rechunk", "status"):
        from ard.cli import commands

        return commands.run(args)
    print(f"ard {command}: not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
