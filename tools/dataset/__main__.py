"""`python -m tools.dataset build | pack | publish | fetch` (LLD §13)."""

from __future__ import annotations

import argparse
from pathlib import Path

from tools.dataset import publish


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m tools.dataset")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("build", help="build the lectures into a new folder")
    command.add_argument("lectures", nargs="*", help="names from lectures/ (default: all)")
    command.add_argument("--sources", type=Path, required=True, help="voices and clips")
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--base", type=Path, help="earlier built set, copied unchanged")
    command = commands.add_parser("pack", help="write the archive of a built set")
    command.add_argument("built", type=Path)
    command.add_argument("--set-version", type=int, required=True)
    command.add_argument("--out", type=Path, required=True, help="folder of the archive")
    command = commands.add_parser("publish", help="create the GitHub release (public!)")
    command.add_argument("archive", type=Path)
    command.add_argument("--set-version", type=int, required=True)
    command.add_argument("--target", default="dev", help="branch or commit of the tag")
    command.add_argument("--reviewed", action="store_true", help="the user agreed to publish")
    command = commands.add_parser("fetch", help="download the set of tests/dataset.toml")
    command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        from tools.dataset.build import build  # needs the `dataset` dependency group

        build(args.lectures, args.sources, args.out, args.base)
    elif args.command == "pack":
        publish.pack(args.built, args.set_version, args.out)
    elif args.command == "publish":
        if not args.reviewed:
            raise SystemExit("publish only after the user's consent: --reviewed (LLD §13.4)")
        publish.publish(args.archive, args.set_version, args.target)
    else:
        publish.fetch(args.out)


if __name__ == "__main__":
    main()
