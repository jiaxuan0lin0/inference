#!/usr/bin/env bash
# Build the separate Point2Pose environment and download its model weights.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
P2P="${POINT2POSE_DIR:-$ROOT/third_party/point-to-pose}"
VENV="${VENV_POINT2POSE:-$ROOT/.venv-point2pose}"
POINT2POSE_COMMIT=51856226610df75e5c06e8de545bd27f7c4ba99c
SAM2_COMMIT=e3623cda3f748df999f76db663f08da7a884a820
LIGHTGLUE_COMMIT=5a650c444718caffc2669dc0094cde908f42dd73
TAPNET_COMMIT=ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b

if [ ! -f "$P2P/configs/realsense/default.yaml" ]; then
    mkdir -p "$(dirname "$P2P")"
    git init -q "$P2P"
    git -C "$P2P" fetch --depth 1 https://github.com/tzuyuan/point-to-pose.git "$POINT2POSE_COMMIT"
    git -C "$P2P" checkout --detach FETCH_HEAD
fi

UV="${UV:-$(command -v uv || true)}"
if [ -z "$UV" ] && [ -x "$ROOT/.venv-perception/bin/uv" ]; then
    UV="$ROOT/.venv-perception/bin/uv"
fi
if [ -n "$UV" ]; then
    [ -x "$VENV/bin/python" ] || "$UV" venv --python 3.11 "$VENV"
    PIP=("$UV" pip install --python "$VENV/bin/python")
else
    [ -x "$VENV/bin/python" ] || python3.11 -m venv "$VENV"
    PIP=("$VENV/bin/python" -m pip install)
fi
touch "$VENV/COLCON_IGNORE"

"${PIP[@]}" torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
"${PIP[@]}" -r "$ROOT/env/requirements-point2pose.txt"

# The real-time SAM2 fork builds a CUDA extension. Use an existing toolkit when available.
FP_CUDA="$ROOT/third_party/FoundationPose-TensorRT/deps/usr/local/cuda-12.4"
if [ -z "${CUDA_HOME:-}" ] && [ -x "$FP_CUDA/bin/nvcc" ]; then
    export CUDA_HOME="$FP_CUDA"
fi
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export MAX_JOBS="${MAX_JOBS:-4}"
NVIDIA_INCLUDES="$(find "$VENV/lib/python3.11/site-packages/nvidia" -type d -name include | paste -sd:)"
export CPATH="$NVIDIA_INCLUDES${CPATH:+:$CPATH}"
"${PIP[@]}" --no-build-isolation --no-deps \
    "git+https://github.com/Gy920/segment-anything-2-real-time.git@$SAM2_COMMIT" \
    "git+https://github.com/cvg/LightGlue.git@$LIGHTGLUE_COMMIT" \
    "git+https://github.com/google-deepmind/tapnet.git@$TAPNET_COMMIT"

fetch_checkpoint() {
    local url="$1" path="$P2P/checkpoints/$2"
    if [ ! -s "$path" ]; then
        mkdir -p "$(dirname "$path")"
        curl -fLsS --retry 3 "$url" -o "$path.part"
        mv "$path.part" "$path"
    fi
}
fetch_checkpoint https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt sam2.1/sam2.1_hiera_small.pt
fetch_checkpoint https://storage.googleapis.com/dm-tapnet/bootstap/causal_bootstapir_checkpoint.pt tapir/causal_bootstapir_checkpoint.pt
