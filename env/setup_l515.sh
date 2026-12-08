#!/usr/bin/env bash
# librealsense 2.54.2 (the last release that supports the L515) with the RSUSB backend (no kernel patches: works under
# WSL2 / usbipd) and pyrealsense2 for the FoundationPose venv's Python 3.10. No sudo here; once beforehand:
#
#   sudo apt-get install -y libusb-1.0-0-dev libudev-dev libssl-dev pkg-config
#   sudo curl -fsSL https://raw.githubusercontent.com/IntelRealSense/librealsense/v2.54.2/config/99-realsense-libusb.rules \
#        -o /etc/udev/rules.d/99-realsense-libusb.rules && sudo udevadm control --reload-rules && sudo udevadm trigger
#
#   bash env/setup_l515.sh        # installs into third_party/librealsense/install, pyrealsense2 into .venv-fp
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/third_party/librealsense"
PREFIX="$SRC/install"
VENV="${VENV_FP:-$ROOT/.venv-fp}"
PYTHON="${PYTHON:-$("${UV:-$HOME/.local/bin/uv}" python find 3.10)}"

[ -d "$SRC/.git" ] || git clone --depth 1 --branch v2.54.2 https://github.com/IntelRealSense/librealsense.git "$SRC"
cmake -S "$SRC" -B "$SRC/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DFORCE_RSUSB_BACKEND=ON -DBUILD_PYTHON_BINDINGS=ON -DPYTHON_EXECUTABLE="$PYTHON" -DPYTHON_INSTALL_DIR="$PREFIX/python" -DCMAKE_INSTALL_RPATH="$PREFIX/lib" \
  -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF -DBUILD_TOOLS=ON -DBUILD_UNIT_TESTS=OFF \
  -DCHECK_FOR_UPDATES=OFF -DBUILD_WITH_CUDA=OFF -DCMAKE_CXX_FLAGS="-Wno-error -include cstdint"  # GCC 13: no implicit <cstdint>
cmake --build "$SRC/build" -j "$(nproc)"
cmake --install "$SRC/build"

# pyrealsense2 (a flat extension module, librealsense2.so found through its RPATH) into the venv through a .pth.
if [ -x "$VENV/bin/python" ]; then
  SITE="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  echo "$PREFIX/python" > "$SITE/pyrealsense2_local.pth"
  "$VENV/bin/python" -c "import pyrealsense2 as rs; print([d.get_info(rs.camera_info.name) for d in rs.context().query_devices()])"
fi
