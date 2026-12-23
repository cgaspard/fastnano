#!/bin/bash
# Create the Python environment fastnano runs in: .venv with Python 3.11 and the official oMLX 0.8.8 wheel.
#   The wheel pins its dependencies (mlx==0.32.5, and git commits of mlx-lm, mlx-vlm, mlx-embeddings and mlx-audio),
#   so git must be installed. The environment takes about 1.1 GB.
#   Uses uv when it is available, otherwise python3.11 -m venv and pip.
#   The overlay depends on oMLX 0.8.8 internals: do not install another oMLX version into this environment.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WHEEL=omlx-0.8.8-cp311-cp311-macosx_15_0_universal2.whl
URL=https://github.com/jundot/omlx/releases/download/v0.8.8/$WHEEL
SHA256=00418ab4ef43f017fa50e669831909a6594548825486462d3448f8bc6a7e29a5

[ "$(uname -sm)" = "Darwin arm64" ] || { echo "fastnano needs an Apple silicon Mac"; exit 1; }
command -v git >/dev/null || { echo "git is required: the wheel's dependencies are installed from git commits"; exit 1; }

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
echo "downloading $WHEEL"
curl -fL --retry 3 -o "$TMP/$WHEEL" "$URL"
GOT="$(shasum -a 256 "$TMP/$WHEEL" | cut -d' ' -f1)"
[ "$GOT" = "$SHA256" ] || { echo "checksum mismatch for $WHEEL: got $GOT, expected $SHA256"; exit 1; }

cd "$HERE"
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv --python 3.11 .venv
  uv pip install --python .venv/bin/python "$TMP/$WHEEL"
else
  PY311="$(command -v python3.11 || true)"
  [ -n "$PY311" ] || { echo "python3.11 not found: install Python 3.11 (or uv) first"; exit 1; }
  [ -x .venv/bin/python ] || "$PY311" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install "$TMP/$WHEEL"
fi

.venv/bin/python - <<'PY'
import importlib.metadata as m
print("installed:", ", ".join(f"{p} {m.version(p)}" for p in ("omlx", "mlx", "mlx-lm", "mlx-vlm")))
assert m.version("omlx") == "0.8.8" and m.version("mlx") == "0.32.5", "unexpected versions"
PY
echo "environment ready: $HERE/.venv"
echo "next: build the checkpoint (see README.md), then ./serve-fast.sh"
