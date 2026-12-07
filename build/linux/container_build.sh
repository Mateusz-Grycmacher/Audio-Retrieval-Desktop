#!/usr/bin/env bash
# Build the AppImage inside ubuntu:22.04 (oldest supported, HLD §8, ADR-0024; LLD §11.2), then run its
# self-test. Used by CI (job container) and locally through build/linux/docker_build.sh.
# Usage (repository root, inside the container, uv on PATH): build/linux/container_build.sh <version>
set -euo pipefail

version="${1:?usage: container_build.sh <version>}"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# binutils: PyInstaller's library analysis. The desktop libraries Qt and QtMultimedia link
# against (GL, xkbcommon, fontconfig, D-Bus, GLib, PulseAudio): present on every desktop,
# installed here so the analysis resolves them and the self-test can load Qt.
apt-get install -y -qq --no-install-recommends ca-certificates curl binutils file \
  libegl1 libgl1 libxkbcommon0 libxkbcommon-x11-0 libfontconfig1 libdbus-1-3 \
  libglib2.0-0 libpulse0 >/dev/null

uv sync --frozen --no-default-groups --group build
rm -rf dist build/.work/pyinstaller
uv run --frozen --no-default-groups --group build pyinstaller build/ard.spec --noconfirm \
  --workpath build/.work/pyinstaller --distpath dist
build/linux/build_appimage.sh "$version"
QT_QPA_PLATFORM=offscreen "dist/ARD-$version-x86_64.AppImage" --appimage-extract-and-run selftest
