#!/bin/bash
# Sets up the grasp-target generation on the top PC (Ubuntu 24.04, NVIDIA driver installed): the Sharpa Dexonomy
# checkout, its Python environment, the CoACD fork and ACVD. Isaac Sim / Isaac Lab is the repository's training
# environment (README.md, sections 2 and 3). See inference/grasp_target/README.md.
#
#   inference/grasp_target/setup_top_pc.sh WORKSPACE
#
# WORKSPACE: where dexonomy_sharpa/, env_dexonomy/ and tools/ go. The Sharpa Dexonomy checkout (commit 05b6fac "feat: add
# Sharpa hand support", with third_party/mujoco_menagerie/sharpa_wave) comes from the private model repository: run
# `hf auth login` once on this PC first.
set -euo pipefail
WS=$(realpath "${1:?workspace directory}")
mkdir -p "$WS/tools"

# Build tools and libraries of the CoACD fork (OpenVDB is fetched by its CMake) and ACVD (VTK 9), EGL for MuJoCo's
# offscreen rendering of the candidates.
sudo apt-get update
sudo apt-get install -y build-essential cmake git python3.12-dev python3.12-venv libeigen3-dev libtbb-dev \
  zlib1g-dev libboost-iostreams-dev libblosc-dev libvtk9-dev libegl1

# Dexonomy's environment (the pins of its pyproject / environment.yml, Python 3.12, CUDA 12.8 PyTorch).
python3.12 -m venv "$WS/env_dexonomy"
PIP="$WS/env_dexonomy/bin/python -m pip"
$PIP install --upgrade pip
$PIP install --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple \
  "torch==2.7.1+cu128"
$PIP install "numpy==2.2.6" "warp-lang==1.8.1" "mujoco==3.3.3" "trimesh[easy]==4.5.3" "matplotlib==3.10.3" \
  "imageio==2.37.0" "qpsolvers[clarabel]==4.8.0" "transforms3d==0.4.2" "hydra-core==1.3.2" "usd-core==25.2" \
  "ruamel.yaml==0.18.10" "ruamel.yaml.clib>=0.2.12" "scipy==1.18.1" "lxml==6.2.1" "pillow==13.0.0"

# The Sharpa Dexonomy checkout: code, configs, the 33 Sharpa templates, the hand MJCF and its menagerie meshes (the
# lab's checkout without .git, assets/object, output and third_party/BODex).
$PIP install "huggingface_hub==0.36.2"
ARCHIVE=$("$WS/env_dexonomy/bin/python" -c 'from huggingface_hub import hf_hub_download; print(hf_hub_download(
    "GayunLam/functional-grasping-checkpoints", "dexonomy/dexonomy_sharpa_05b6fac.tar.gz",
    revision="b5236b16a5fc89dcef93a8c6ef07da890f3fe1c1"))')
tar -xzf "$ARCHIVE" -C "$WS"
test -f "$WS/dexonomy_sharpa/assets/hand/sharpa/right.xml"
test -d "$WS/dexonomy_sharpa/third_party/mujoco_menagerie/sharpa_wave"

# MeshProcess's tools: JYChen18's CoACD fork (decomposition and OpenVDB manifold) and ACVD (remeshing).
git clone --recursive https://github.com/JYChen18/CoACD.git "$WS/tools/CoACD"
git -C "$WS/tools/CoACD" checkout 80c4465eccb58f2f6810003f1cc45024f182862e
git -C "$WS/tools/CoACD" submodule update --init --recursive
cmake -S "$WS/tools/CoACD" -B "$WS/tools/CoACD/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$WS/tools/CoACD/build" --target main -j "$(nproc)"
git clone https://github.com/valette/ACVD.git "$WS/tools/ACVD"
git -C "$WS/tools/ACVD" checkout 1b464b27ea784dc63b547c40c4750fd071b1f1b5
cmake -S "$WS/tools/ACVD" -B "$WS/tools/ACVD/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$WS/tools/ACVD/build" -j "$(nproc)"

cat <<EOF
Done. The grasp_targets section of inference/ros2/src/bringup/config/inference.yaml:
  dexonomy_python: $WS/env_dexonomy/bin/python
  dexonomy: $WS/dexonomy_sharpa
  coacd: $WS/tools/CoACD/build/main
  acvd: $WS/tools/ACVD/build/bin/ACVD
  isaaclab_python: <the Isaac Lab environment>/bin/python
  workers: $(nproc)
EOF
