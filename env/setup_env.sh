#!/usr/bin/env bash
# Build the real-robot inference environment: a Python 3.12 venv (Ubuntu 24.04's, the ROS 2 Jazzy interpreter) with
# the runtime's packages and Isaac Lab's source packages (no Isaac Sim). Usage:
#
#   bash env/setup_env.sh                 # venv at <repository>/.venv
#   VENV=/path/venv bash env/setup_env.sh
#   WITH_POINTNET2=1 bash env/setup_env.sh  # also build the PointNet++ CUDA op (optional: a torch fallback exists)
#
# Needs: uv (https://docs.astral.sh/uv/) or python3.12-venv; git; network access to PyPI and download.pytorch.org.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$ROOT/.venv}"
PYTHON="${PYTHON:-/usr/bin/python3.12}"
ISAACLAB_DIR="${ISAACLAB_DIR:-$ROOT/third_party/IsaacLab}"
ISAACLAB_COMMIT=2e44ddb2e19536579140496023b5ccb060bc4152

echo "[env] root: $ROOT"
echo "[env] venv: $VENV (python: $PYTHON)"

# 1. Isaac Lab source at the training's commit (only the Python packages are used; nothing is built).
if [ ! -d "$ISAACLAB_DIR/.git" ]; then
  git clone --filter=blob:none https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_DIR"
fi
git -C "$ISAACLAB_DIR" fetch -q origin "$ISAACLAB_COMMIT" 2>/dev/null || true
git -C "$ISAACLAB_DIR" checkout -q "$ISAACLAB_COMMIT"

# 2. The venv. --system-site-packages: ROS 2's Python dependencies (yaml, lark, catkin_pkg, ...) live in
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

# 3. Packages.
"${PIP[@]}" -r "$ROOT/env/requirements-runtime.txt"
"${PIP[@]}" --no-deps \
  -e "$ISAACLAB_DIR/source/isaaclab" \
  -e "$ISAACLAB_DIR/source/isaaclab_physx" \
  -e "$ISAACLAB_DIR/source/isaaclab_rl"

if [ "${WITH_POINTNET2:-0}" = "1" ]; then
  (cd "$ROOT" && "$VENV/bin/python" scripts/setup/install_pointnet2.py)
fi

# 4. Activation hook: the repository root on PYTHONPATH (the nodes import inference / manipulation from it).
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
