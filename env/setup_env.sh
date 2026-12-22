#!/usr/bin/env bash
# Build the real-robot inference environment: a Python 3.12 venv (Ubuntu 24.04's, the ROS 2 Jazzy interpreter) with
# the runtime's packages, and the policy's C++ core compiled for this machine. Usage:
#
#   bash env/setup_env.sh                 # venv at <repository>/.venv
#   VENV=/path/venv bash env/setup_env.sh
#
# Needs: uv (https://docs.astral.sh/uv/) or python3.12-venv; g++ (C++17); network access to PyPI and download.pytorch.org.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$ROOT/.venv}"
PYTHON="${PYTHON:-/usr/bin/python3.12}"

echo "[env] root: $ROOT"
echo "[env] venv: $VENV (python: $PYTHON)"

# 1. The venv. --system-site-packages: ROS 2's Python dependencies (yaml, lark, catkin_pkg, ...) live in
#    /usr/lib/python3/dist-packages; the venv's own numpy / torch shadow the system ones.
if command -v uv >/dev/null 2>&1; then
  [ -d "$VENV" ] || uv venv --python "$PYTHON" --system-site-packages "$VENV"
  PIP=(uv pip install --python "$VENV/bin/python" --index-strategy unsafe-best-match)
else
  [ -d "$VENV" ] || "$PYTHON" -m venv --system-site-packages "$VENV"
  "$VENV/bin/python" -m pip install -q --upgrade pip
  PIP=("$VENV/bin/python" -m pip install)
fi
touch "$VENV/COLCON_IGNORE"   # keep colcon out of the venv

# 2. Packages.
"${PIP[@]}" -r "$ROOT/env/requirements-runtime.txt"

# 3. The policy core (inference/core/_build; recompiled by itself when a source or the machine changes).
command -v g++ >/dev/null || { echo "[env] g++ is missing: sudo apt install build-essential"; exit 1; }
(cd "$ROOT" && "$VENV/bin/python" -m inference.core)

# 4. Activation hook: the repository root on PYTHONPATH (the nodes import inference from it).
ACTIVATE_HOOK="# fg_inference"
if ! grep -q "$ACTIVATE_HOOK" "$VENV/bin/activate"; then
  cat >> "$VENV/bin/activate" <<EOF

$ACTIVATE_HOOK
export FG_INFERENCE_ROOT="$ROOT"
export PYTHONPATH="$ROOT\${PYTHONPATH:+:\$PYTHONPATH}"
if [ -f "$ROOT/env/site.env" ]; then set -a; . "$ROOT/env/site.env"; set +a; fi
EOF
fi

echo "[env] done. Next:"
echo "  source $VENV/bin/activate && python $ROOT/env/check_env.py"
