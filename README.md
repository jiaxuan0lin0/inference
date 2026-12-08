# Functional grasping inference (FR3 + Sharpa Wave)

Real-robot inference for the `aot_fr3_T5_nt` policy (`model_7000`, SAPG block 1): policy server over ZeroMQ and
L515 + FoundationPose perception. No Isaac Sim, no ROS.

## Setup

```bash
git clone --recursive git@github.com:jiaxuan0lin0/inference.git
cd inference
bash env/setup_env.sh          # policy env: .venv
bash env/setup_fp_env.sh       # perception env: .venv-fp (FoundationPose-TensorRT)
bash env/setup_l515.sh         # librealsense 2.54.2 for the L515
source .venv/bin/activate
hf auth login                  # checkpoints: GayunLam/functional-grasping-checkpoints (private)
python env/check_env.py --runtime
```

WSL / L515 / clock setup: [`env/PERCEPTION.md`](env/PERCEPTION.md).

## Run

```bash
# Policy server
source .venv/bin/activate
python -m inference.zmq_io.policy_server            # --hold: hold the start pose (link test)
python -m inference.zmq_io.robot_client --fake      # simulated robot, for testing without hardware

# Perception
source .venv-fp/bin/activate
python -m inference.perception.fp_live --l515 --mesh OBJECT.obj --calibration CAMERA.yaml --policy-host 127.0.0.1

# Operator
python -m inference.zmq_io.run_grasp --host HOST pick --targets DIR/targets.npz --label 3
python -m inference.zmq_io.run_grasp --host HOST cancel
```

## ZeroMQ ports

| Port | Direction | Messages |
|---|---|---|
| 5555 | robot / perception → policy | `arm_state`, `hand_state`, `object_pose` |
| 5556 | policy → robot | `arm_target` (60 Hz) |
| 5557 | policy → robot | `hand_command` (240 Hz) |
| 5558 | policy → any | diagnostics |
| 5559 | operator ↔ policy | `run_grasp`, `cancel`, `status` |

Message format: [`inference/zmq_io/protocol.py`](inference/zmq_io/protocol.py). Low-level PC requirements:
[`inference/zmq_io/README.md`](inference/zmq_io/README.md), [`inference/ROBOT_SETTINGS.md`](inference/ROBOT_SETTINGS.md).

## Layout

| Path | Contents |
|---|---|
| `inference/runtime/` | `InferenceRuntime` |
| `inference/zmq_io/` | ZeroMQ protocol, policy server, robot client, operator CLI |
| `inference/perception/` | live FoundationPose, pose fusion, mesh alignment, segmentation |
| `inference/grasp_target/` | grasp target generation |
| `manipulation/` | training code used by the runtime |
| `evalbench/` | the MuJoCo test of the policy with the `gt` / `gt_noise` / FoundationPose observation ([`inference/README.md`](inference/README.md)) |
| `assets/` | robot assets (`sharpa_wave` is a submodule); FR3 + Sharpa URDF: `assets/fr3_sharpa/urdf/fr3_sharpa_v3_axialnut.urdf` |
| `env/` | environment setup and checks |
| `tests/inference/` | tests |
