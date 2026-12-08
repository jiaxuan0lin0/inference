# Functional grasping: real-robot inference (FR3 + Sharpa Wave)

Deployment package of the `aot_fr3_T5_nt` policy (`model_7800`, SAPG block 1) from
[`jiaxuan0lin0/functional_grasping`](https://github.com/jiaxuan0lin0/functional_grasping): the ROS-free inference runtime,
the training code it reuses, the robot assets, a ZeroMQ link to the low-level robot PC, and a ROS-free perception
pipeline (Intel RealSense L515 + FoundationPose with TensorRT + a Kalman filter). No Isaac Sim is needed.

中文说明：[README.zh-CN.md](README.zh-CN.md)

## Architecture

```
 Perception + policy PC (this repository)                                   Low-level robot PC
 ┌──────────────────────────────────────────────────────────────┐          ┌──────────────────────────────┐
 │ L515 ─► FoundationPose (TensorRT) ─► PoseFusion (Kalman)     │          │ FR3 (libfranka, 1 kHz)       │
 │            inference/perception/fp_live.py   │ object_pose   │          │ Sharpa Wave (SDK, Ethernet)  │
 │                                              ▼               │  ZeroMQ  │                              │
 │ policy_server (InferenceRuntime, 60 Hz) ◄── :5555 state ◄────┼──────────┼─ arm_state / hand_state      │
 │                                         ──► :5556 arm_target ┼──────────┼─► 60 Hz joint targets        │
 │                                         ──► :5557 hand_cmd ──┼──────────┼─► 240 Hz MIT commands        │
 │ operator: run_grasp ──► :5559 run_grasp / cancel / status    │          │                              │
 └──────────────────────────────────────────────────────────────┘          └──────────────────────────────┘
```

The message fields, units, joint orders and clock rules are documented at the top of
[`inference/zmq_io/protocol.py`](inference/zmq_io/protocol.py); what the low-level PC has to do is listed in
[`inference/zmq_io/README.md`](inference/zmq_io/README.md).

## Quick start

```bash
git clone --recursive git@github.com:jiaxuan0lin0/inference.git   # assets/sharpa_wave is a submodule
cd inference

# Policy environment: .venv (Python 3.12, torch 2.11 cu128, IsaacLab source packages without Isaac Sim)
bash env/setup_env.sh
source .venv/bin/activate
hf auth login                              # the model repository is private
python env/check_env.py --runtime          # packages, imports, assets, shape encoder, InferenceRuntime from the checkpoint
python -m pytest tests/inference/zmq       # the ZeroMQ link against a simulated robot
```

Perception environment (`.venv-fp`, Python 3.10, CUDA 12.4 / TensorRT 10.9 installed locally, no sudo) and the
one-time Windows / WSL setup (usbipd for the L515, clock synchronization):
[`env/PERCEPTION.md`](env/PERCEPTION.md).

```bash
bash env/setup_fp_env.sh    # FoundationPose-TensorRT + FP16 engines (~12 GB of downloads, ~30 min)
bash env/setup_l515.sh      # librealsense 2.54.2 (the last release supporting the L515) + pyrealsense2
```

## Running

```bash
# Policy server (binds all ports)
source .venv/bin/activate
python -m inference.zmq_io.policy_server                 # the policy
python -m inference.zmq_io.policy_server --hold          # link test: holds the episode's start pose, no policy

# Without the robot: a simulated low-level PC (arm/hand states at 1 kHz, object pose at 30 Hz)
python -m inference.zmq_io.robot_client --fake --policy-host 127.0.0.1

# Perception (in .venv-fp): draw a box around the object on the first frame to register it
source .venv-fp/bin/activate
python -m inference.perception.fp_live --l515 --mesh OBJECT.obj --calibration camera_0.yaml --policy-host 127.0.0.1
python -m inference.perception.fp_live --replay data/fp_demo/mustard0 \
    --mesh data/fp_demo/mustard0/mesh/textured_simple.obj --no-publish   # replay FoundationPose's mustard0 demo (not in git)

# Operator
python -m inference.zmq_io.run_grasp --host <policy PC> status
python -m inference.zmq_io.run_grasp --host <policy PC> pick --targets DIR/targets.npz --label 3 --lift-height-m 0.30
python -m inference.zmq_io.run_grasp --host <policy PC> cancel
```

## Model files

Downloaded on first use from the private Hugging Face repository `GayunLam/functional-grasping-checkpoints` at
pinned commits (configured in [`inference/zmq_io/config.yaml`](inference/zmq_io/config.yaml); set `checkpoint_path` /
`shape_encoder_path` to use local copies):

| File | Commit | Use |
|---|---|---|
| `aot_fr3_T5_nt/model_7800.pt` (180 MB) | `d2cc6c81` | the policy |
| `shape_encoder/frozen_shape_encoder_v2_local.pt` (1.58 GB) | `10a162a4` | encodes a new object's mesh into the policy's `object_shape` input |

The training's shape table is not needed: a new object's mesh (metres, closed, origin at its bounding-box centre) is
encoded when an episode starts.

## Measured performance

RTX 4070 Laptop (8 GB), Windows + WSL2 (Ubuntu 24.04), 2026-12-08:

| | Result |
|---|---|
| Policy step on the CPU (batch 1) | 10–11 ms median, 14 ms p99; no skipped steps at 60 Hz (CUDA: 15 ms, some skipped) |
| L515 via usbipd (color 960×540 + depth 640×480) | 30 Hz, 1 of 418 frames dropped; capture to host 34–49 ms |
| FoundationPose registration (252 hypotheses) | about 2 s (7–9 s on the first call: JIT and warm-up) |
| FoundationPose tracking, 1 refine iteration | 17–24 ms; vs. 3 iterations 0.2 mm / 0.26° median, 2.2 mm / 1.0° p95 |
| Kalman fusion (`PoseFusion.add`) | 1 ms |
| Perception at 30 Hz, tracking + fusion | 29–30 Hz, pose 19–25 ms old at publication (median) |
| Perception and policy server together | neither slows down: 900 policy steps, none skipped |

The object pose is about 55–75 ms old when the policy reads it (camera 30–50 ms + tracking and fusion 20–25 ms); the
policy was trained with delays up to 150 ms. Keep BLAS / OpenMP single-threaded in the perception process (set by
`fp_live` and `.venv-fp/bin/activate`): spinning OpenBLAS threads doubled the tracking time.

## Layout

| Path | Contents |
|---|---|
| `inference/runtime/` | `InferenceRuntime`: reads the checkpoint, builds the observations, outputs FR3 joint targets and Sharpa MIT commands |
| `inference/zmq_io/` | ZeroMQ protocol, policy server, low-level PC reference client (`RobotLink`) and simulator (`FakeRobot`), operator CLI |
| `inference/perception/` | `fp_live.py` (L515 → FoundationPose → fusion → ZeroMQ), `pose_fusion.py`, `mesh_alignment.py`, `segmentation.py` (SAM 3) |
| `inference/grasp_target/` | Grasp target generation for a new object (Dexonomy, CoACD, ACVD; separate environments) |
| `inference/ros2/src/` | The original ROS 2 packages (`bringup`, `policy_node`, `l515_camera`, `perception_nodes`, `inference_msgs`) |
| `inference/ROBOT_SETTINGS.md`, `robot_settings.yaml` | Gains, limits and timing the low-level PC must match (exported from the checkpoint; do not edit) |
| `manipulation/` | The training code the runtime imports (`.py` and small JSON only; training data caches removed) |
| `assets/` | URDFs, collision hulls, keypoints, joint-limit tables; `sharpa_wave` is a submodule (sharpa-urdf-usd-xml at `6eea427`) |
| `env/` | Environment setup and checks: policy (`setup_env.sh`), perception (`setup_fp_env.sh`, `setup_l515.sh`), `PERCEPTION.md` |
| `tests/inference/` | Tests of the inference code (`tests/inference/zmq`: the ZeroMQ link) |

The layout follows the original repository, so imports are unchanged; the repository root must be on `PYTHONPATH`
(`.venv/bin/activate` sets it).

## Status

Done and tested on this laptop: the policy environment, the ZeroMQ policy server against a simulated robot, the L515
in WSL, FoundationPose timing on a recorded sequence. Still to do:

- the low-level PC side of the ZeroMQ protocol (FR3 + Sharpa), then `--hold` and policy runs on the robot;
- network access from the low-level PC into WSL (mirrored networking) and clock synchronization between the PCs;
- object onboarding without ROS: SAM 3D mesh, mesh alignment, SAM 3 registration mask, re-registration on tracking
  loss, camera extrinsic calibration;
- grasp target generation (`inference/grasp_target`).

## Provenance

Extracted from `jiaxuan0lin0/functional_grasping`: branch `feat/real-inference-t5nt-20261208` at `f4b5c53d3` plus the
deployment work of branch `deploy/wsl-zmq-perception` (`52ee553`). Not included: training scripts and data caches,
`tactile/`, `docs/`.
