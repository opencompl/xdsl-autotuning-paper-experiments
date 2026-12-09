#!/usr/bin/env bash

set -euo pipefail

# Avoid hardlinks across bind mounts (uv warns on Docker volumes).
export UV_LINK_MODE=copy

# Install the editable project and sync dependencies to the mounted lockfile,
# removing obsolete packages inherited from the image.
if [ -f /src/pyproject.toml ]; then
  uv sync --directory /src --locked
fi

exec "$@"
