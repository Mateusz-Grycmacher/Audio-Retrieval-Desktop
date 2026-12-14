"""The archive of a built set, its GitHub release and its download (LLD §13.4).

`fetch` uses only the standard library: CI runs it without the `dataset` dependency group.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tomllib
import urllib.request
import zipfile
from pathlib import Path

PINNED = Path(__file__).parents[2] / "tests" / "dataset.toml"


def pack(built: Path, version: int, folder: Path) -> Path:
    """Writes `ARD-testdata-v<version>.zip`; the same set always gives the same archive."""
    _check_manifest(built)
    archive = folder / f"ARD-testdata-v{version}.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as out:
        for path in _files(built):
            entry = zipfile.ZipInfo(path.relative_to(built).as_posix(), (2026, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            out.writestr(entry, path.read_bytes())
    print(f"{archive}: {archive.stat().st_size / 1e6:.1f} MB, SHA-256 {_sha256(archive)}")
    return archive


def publish(archive: Path, version: int, target: str) -> None:
    """Creates the release and pins it in `tests/dataset.toml`. `gh` refuses an existing tag."""
    tag = f"testdata-v{version}"
    if archive.name != f"ARD-{tag}.zip":
        raise SystemExit(f"{archive.name} is not the archive of {tag}")
    if _gh("release", "list", "--json", "tagName", "--jq", f'.[]|select(.tagName=="{tag}")'):
        raise SystemExit(f"{tag} is published already: a correction is a new version")
    repository = _gh("repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner")
    notes = (
        "Synthetic Polish lectures for the tests of the project (ADR-0019). Invented content, "
        "not an application release. Licence and sources: LICENSE.txt in the archive."
    )
    title = f"Test data v{version}"
    _gh(
        *("release", "create", tag, str(archive), "--target", target, "--latest=false"),
        *("--title", title, "--notes", notes),
    )
    url = f"https://github.com/{repository}/releases/download/{tag}/{archive.name}"
    PINNED.write_text(
        "# Synthetic lecture set used by the tests (LLD §13.4), written by `publish`.\n"
        f'version = {version}\nurl = "{url}"\n'
        f'size = {archive.stat().st_size}\nsha256 = "{_sha256(archive)}"\n',
        encoding="utf-8",
    )
    print(f"published {url}")


def fetch(folder: Path) -> None:
    """Puts the pinned set into the new folder `folder`; nothing is unpacked before the check."""
    pinned = tomllib.loads(PINNED.read_text(encoding="utf-8"))
    if not pinned["url"].startswith("https://github.com/"):
        raise SystemExit("unexpected address of the set")
    folder.mkdir(parents=True)
    archive = folder / "set.zip"
    with urllib.request.urlopen(pinned["url"], timeout=60) as source:  # noqa: S310  # https only
        archive.write_bytes(source.read(pinned["size"] + 1))
    if _sha256(archive) != pinned["sha256"]:
        archive.unlink()
        raise SystemExit("the downloaded set has another SHA-256 than tests/dataset.toml")
    with zipfile.ZipFile(archive) as packed:
        packed.extractall(folder)
    archive.unlink()
    _check_manifest(folder)


def _files(built: Path) -> list[Path]:
    return sorted(p for p in built.rglob("*") if p.is_file())


def _check_manifest(built: Path) -> None:
    listed = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
    found = {p.relative_to(built).as_posix(): _sha256(p) for p in _files(built)}
    found.pop("manifest.json")
    if found != listed:
        raise SystemExit(f"{built} does not match its manifest.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _gh(*arguments: str) -> str:
    done = subprocess.run(  # noqa: S603
        ["gh", *arguments],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return done.stdout.strip()
