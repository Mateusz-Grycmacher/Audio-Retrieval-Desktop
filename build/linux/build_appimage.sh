#!/usr/bin/env bash
# Package the PyInstaller onedir output (dist/ard) as an AppImage (LLD §11.2).
# Usage: build/linux/build_appimage.sh <version>   (from the repository root)
# Output: dist/ARD-<version>-x86_64.AppImage
set -euo pipefail

version="${1:?usage: build_appimage.sh <version>}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
dist="$root/dist"
tools="$root/build/.work/appimage-tools"
appdir="$root/build/.work/AppDir"

# Pinned tools (version + SHA-256); appimagetool would otherwise fetch the runtime itself.
APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage"
APPIMAGETOOL_SHA256="ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"
RUNTIME_URL="https://github.com/AppImage/type2-runtime/releases/download/20251108/runtime-x86_64"
RUNTIME_SHA256="2fca8b443c92510f1483a883f60061ad09b46b978b2631c807cd873a47ec260d"

fetch() {  # url sha256 dest
  if [ ! -f "$3" ] || ! echo "$2  $3" | sha256sum -c --status; then
    curl --fail --location --silent --show-error --proto '=https' --output "$3.part" "$1"
    echo "$2  $3.part" | sha256sum -c --quiet
    mv "$3.part" "$3"
  fi
}

[ -x "$dist/ard/ard" ] || { echo "dist/ard/ard missing: run PyInstaller with build/ard.spec first" >&2; exit 1; }
mkdir -p "$tools"
fetch "$APPIMAGETOOL_URL" "$APPIMAGETOOL_SHA256" "$tools/appimagetool"
fetch "$RUNTIME_URL" "$RUNTIME_SHA256" "$tools/runtime-x86_64"
chmod +x "$tools/appimagetool"

rm -rf "$appdir"
mkdir -p "$appdir/usr/lib"
cp -a "$dist/ard" "$appdir/usr/lib/ard"
install -m 755 "$root/build/linux/AppRun" "$appdir/AppRun"
install -m 644 "$root/build/linux/ard.desktop" "$appdir/ard.desktop"
install -m 644 "$root/build/icons/ard.png" "$appdir/ard.png"
ln -s ard.png "$appdir/.DirIcon"

out="$dist/ARD-$version-x86_64.AppImage"
rm -f "$out"
# No FUSE in containers: run appimagetool extracted.
# zstd level 19 with 1 MiB blocks: about 0.1 GiB smaller than the default, keeping the file
# below the 2 GiB release asset limit (the CUDA libraries are most of it).
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$tools/appimagetool" --no-appstream --comp zstd \
  --mksquashfs-opt -Xcompression-level --mksquashfs-opt 19 \
  --mksquashfs-opt -b --mksquashfs-opt 1M \
  --runtime-file "$tools/runtime-x86_64" "$appdir" "$out"
echo "$out"
