#!/usr/bin/env bash
# Local AppImage build in Docker, the same way as CI (LLD §11.2).
# Usage (repository root): build/linux/docker_build.sh [version]   (default: the project version)
set -euo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
version="${1:-$(cd "$root" && uv version --short)}"
uv_bin="$(command -v uv)"

docker run --rm \
  -v "$root:/src" -w /src \
  -v "$uv_bin:/usr/local/bin/uv:ro" \
  -v ard-uv-cache:/root/.cache/uv \
  -e UV_PROJECT_ENVIRONMENT=/opt/venv \
  -e UV_PYTHON_INSTALL_DIR=/root/.cache/uv/python \
  ubuntu:22.04 \
  bash -c "build/linux/container_build.sh '$version'; status=\$?; chown -R $(id -u):$(id -g) dist build/.work; exit \$status"
