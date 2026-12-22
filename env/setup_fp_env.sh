#!/usr/bin/env bash
# FoundationPose with TensorRT (seawee1/FoundationPose-TensorRT, no ROS) in its own venv: Python 3.11, PyTorch 2.5 cu124,
# nvdiffrast, pytorch3d, TensorRT 10.9 (FP16 engines). CUDA 12.4 / cuDNN 9.8 / TensorRT 10.9 go into the checkout's deps/ (the
# project's scripts/deps.sh: ~12 GB of downloads from NVIDIA, no sudo). Usage:
#
#   bash env/setup_fp_env.sh                 # venv at <repository>/.venv-fp, engines with batch 252
#   REFINER_BATCH=126 bash env/setup_fp_env.sh  # smaller refiner engine batch (less VRAM to build)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FP_DIR="${FP_DIR:-$ROOT/third_party/FoundationPose-TensorRT}"
FP_COMMIT=60da93f54f38285055a2354307cbf52c63c861d4
VENV="${VENV_FP:-$ROOT/.venv-fp}"
CHUNK_SIZE="${CHUNK_SIZE:-252}"
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"

if [ ! -d "$FP_DIR/.git" ]; then
  git clone https://github.com/seawee1/FoundationPose-TensorRT.git "$FP_DIR"
fi
git -C "$FP_DIR" checkout -q "$FP_COMMIT"

# 1. CUDA 12.4 + cuDNN 9.8 + TensorRT 10.9 into $FP_DIR/deps (first run downloads them).
# shellcheck disable=SC1091
source "$FP_DIR/scripts/deps.sh"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"   # deps.sh reads it unguarded
set +u; activate_deps; set -u
# Ubuntu 24.04's GCC 13.3 is newer than CUDA 12.4's supported host compilers.
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-} -allow-unsupported-compiler"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"   # RTX 40 (Ada); 8.6 for RTX 30, 12.0 for RTX 50
export MAX_JOBS="${MAX_JOBS:-$(( $(free -g | awk '/Mem:/{print $2}') / 2 ))}"   # ~2 GB RAM per CUDA/torch compile job

# 2. The venv (uv's managed Python 3.11, which ships its headers; Warp 1.20 and MuJoCo 4.2 need 3.11).
[ -d "$VENV" ] || "$UV" venv --python 3.11 "$VENV"
PIP=("$UV" pip install --python "$VENV/bin/python")
"${PIP[@]}" torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu124
"${PIP[@]}" setuptools wheel ninja "numpy<2"
"${PIP[@]}" --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git@729261dc64c4241ea36efda84fbf532cc8b425b8"
"${PIP[@]}" trimesh imageio opencv-python open3d warp-lang==1.20.1 kornia==0.7.2 gdown transformations "numpy<2"
"${PIP[@]}" --no-build-isolation \
  "git+https://github.com/facebookresearch/pytorch3d.git@d098beb7a7f92ee226de97b1b7905ee735aeed56"
"${PIP[@]}" "$TENSORRT_HOME/python/tensorrt-10.9.0.34-cp311-none-linux_x86_64.whl"
"${PIP[@]}" -e "$FP_DIR"
# Our perception process: the ZeroMQ link, the pose fusion, the MuJoCo camera (inference.perception), and the native
# camera and depth code (inference/core, g++).
"${PIP[@]}" pyzmq msgpack pyyaml scipy mujoco==4.2.0 "numpy<2"
(cd "$ROOT" && "$VENV/bin/python" -m inference.core)

# 3. FP16 TensorRT engines from the Isaac ROS FoundationPose ONNX models (NGC 1.0.1_onnx). The project's
#    convert_onnx.sh builds FP32 engines: at batch 252 the FP32 refiner does not build in 8 GB and the FP32 scorer
#    is 2.6x slower. The scorer ranks all hypotheses of a registration together, so it keeps the full batch; the
#    refiner is per hypothesis (the wrapper reads each engine's max batch and splits larger batches).
#    The wrapper opens weights/tensorrt/{refiner,scorer}_cs<CHUNK_SIZE>.plan: those are links to the FP16 engines.
W="$FP_DIR/weights"
mkdir -p "$W/onnx" "$W/tensorrt"
NGC=https://api.ngc.nvidia.com/v2/models/nvidia/isaac/foundationpose/versions/1.0.1_onnx/files
for model in refine score; do
  [ -f "$W/onnx/${model}_model.onnx" ] || wget -q "$NGC/${model}_model.onnx" -O "$W/onnx/${model}_model.onnx"
done
REFINER_BATCH="${REFINER_BATCH:-$CHUNK_SIZE}"
build() {  # build <onnx> <engine> <max batch>
  [ -f "$2" ] && return
  trtexec --onnx="$1" --fp16 --minShapes=input1:1x160x160x6,input2:1x160x160x6 \
    --optShapes=input1:${3}x160x160x6,input2:${3}x160x160x6 \
    --maxShapes=input1:${3}x160x160x6,input2:${3}x160x160x6 --saveEngine="$2" > "$2.log" 2>&1 \
    || { tail -5 "$2.log"; echo "[fp] engine build failed: $2 (try REFINER_BATCH=126)"; exit 1; }
}
build "$W/onnx/refine_model.onnx" "$W/tensorrt/refiner_fp16_b${REFINER_BATCH}.plan" "$REFINER_BATCH"
build "$W/onnx/score_model.onnx" "$W/tensorrt/scorer_fp16_b${CHUNK_SIZE}.plan" "$CHUNK_SIZE"
ln -sf "refiner_fp16_b${REFINER_BATCH}.plan" "$W/tensorrt/refiner_cs${CHUNK_SIZE}.plan"
ln -sf "scorer_fp16_b${CHUNK_SIZE}.plan" "$W/tensorrt/scorer_cs${CHUNK_SIZE}.plan"

# 4. Activation hook: the CUDA / TensorRT libraries and this repository on PYTHONPATH.
HOOK="# fg_inference foundationpose"
if ! grep -q "$HOOK" "$VENV/bin/activate"; then
  cat >> "$VENV/bin/activate" <<EOF

$HOOK
export FG_INFERENCE_ROOT="$ROOT"
export FP_TRT_DIR="$FP_DIR"
export CUDA_HOME="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$TENSORRT_HOME/bin:\$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$TENSORRT_HOME/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export PYTHONPATH="$ROOT\${PYTHONPATH:+:\$PYTHONPATH}"
# Single-threaded BLAS / OpenMP: spinning worker threads slow the tracking step (inference/perception/fp_live.py).
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
EOF
fi
set +u; deactivate_deps; set -u
echo "[fp] done: source $VENV/bin/activate"
