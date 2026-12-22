# Real-robot inference: deployment

The trained AdjustOnTable policy on the real FR3 + Sharpa Wave. Two machines are involved:

- **The robot PC** (the top PC). It runs the ROS 2 bringup (`inference/ros2/src/bringup`, `config/inference.yaml`):
  the L515 cameras, perception, the policy node and the grasp-target generation.
- **The low-level PC.** It runs the FR3 and Sharpa controllers with `robot_settings.yaml` (`ROBOT_SETTINGS.md`).

| Part | Code | Notes |
|---|---|---|
| The policy | `runtime/` and its C++ core `core/` (ROS-free), `zmq_io/`, `ros2/src/policy_node` | See `runtime/runtime.py` for frames and calibration. |
| Perception | `perception/`, `ros2/src/perception_nodes`, `ros2/src/l515_camera` | |
| Grasp targets of a new object | `grasp_target/` | See `grasp_target/README.md`. |
| The low-level PC's settings | `ROBOT_SETTINGS.md`, `robot_settings.yaml` | Exported from the checkpoint by `tools/export_robot_settings.py`. |
| Checks against Isaac Lab | `tools/capture_isaaclab.py`, `tools/compare_isaaclab.py` | Cluster only. |

The runtime plays the checkpoints of the training line of `6773c54` (schema 211). It is this repository's own code: the
control step - readings, object geometry, network, commands - is the C++ core `core/`, checked against the training code
step by step; PyTorch only reads the checkpoint and encodes a new object. No training code and no simulator is imported.

What differs from the earlier line (`aot_fr3_padfric/model_4900.pt`), whose checkpoints need the code of commit `64c20cf`:

- the commands are executed as the policy asks, without the command filter; the steps are 0.8 times as large (hand 0.02 rad
  per step, arm 0.64 / 0.96 rad/s and 4 rad/s^2);
- the hand's gains, command range and effort limits on the robot are unchanged (`ROBOT_SETTINGS.md` lists every value).

A checkpoint the runtime was not written for is refused when it is loaded. To deploy one, set `policy.checkpoint_path` to its
`model_<N>.pt` (or the three `checkpoint_*` fields to a published one) and `policy.block` to its best SAPG block, and export
`robot_settings.yaml` from the same file with `tools/export_robot_settings.py`.

## Files the robot PC needs

Deploy-time code reads no cluster path. The policy runtime reads:

- the repository's tracked files `assets/fr3_sharpa/fr3_w01_pla_p4_v3_axialnut_adapter.npz`,
  `assets/fr3_sharpa/fr3_sharpa_hifi_newton_collision_hulls.npz` and `assets/sharpa_hand_keypoints/hand_keypoints_usd.json`;
- the submodule's `wave_01/right_sharpa_wave/right_sharpa_wave.urdf`;
- the checkpoint, the shape encoder and the object mesh it is given;
- the Python environment's packages; the core is compiled with g++ into `core/_build/`.

The other code paths read only files from this repository or the paths set in `inference.yaml`.

| Item | Used by | Source | How to get it |
|---|---|---|---|
| This repository: `inference/` and the tracked `assets/` (adapter, collision hulls, hand keypoints). `manipulation/`, `scripts/` and `evalbench/` are for the cluster | Every node | git | Clone this branch with its submodule. |
| `assets/sharpa_wave`: the Sharpa URDF, USD and meshes | The policy (hand URDF); `contact_measure` (hand USD) | Git submodule `github.com/sharpa-robotics/sharpa-urdf-usd-xml` at `6eea427` | `git submodule update --init assets/sharpa_wave` |
| The policy checkpoint | The policy | Hugging Face `GayunLam/functional-grasping-checkpoints` (public), or a local file | Named in `zmq_io/config.yaml` and `ros2/src/bringup/config/inference.yaml`; downloaded into the Hub cache at startup, no login. |
| The frozen v2 shape encoder (`set_object` encodes the object with it) | `policy_node` | Hugging Face, same repository, `shape_encoder/frozen_shape_encoder_v2_local.pt` (1.58 GB), revision `10a162a` | Downloaded at the node's start, like the checkpoint. |
| The policy's Python environment: `env/requirements-runtime.txt` (PyTorch, NumPy, SciPy, trimesh, MuJoCo for the twin) and g++ | The policy | pip | `bash env/setup_env.sh` |
| Isaac Sim 6.0.1 (the Kit app) and the training environment | `contact_measure` in the grasp-target generation (cluster) | NVIDIA (pip) | `requirements-isaaclab.txt`. |
| ROS 2 Jazzy and this repository's ROS packages (`inference/ros2/src`: `inference_msgs`, `bringup`, `policy_node`, `perception_nodes`, `l515_camera`) | The bringup | apt; `colcon build` | Build `inference/ros2` with colcon. |
| Isaac ROS FoundationPose 4.x, the NGC `foundationpose` 1.0.1 ONNX models and their TensorRT engines | Tracking | NVIDIA Isaac ROS (apt), NGC | The package's quickstart (engines with trtexec). Set `foundationpose.*` in `inference.yaml`. |
| SAM 3: the `sam3` package in its own venv (torch, numpy < 2), plus `sam3.pt` | Segmentation | Meta's SAM 3 release (the weights are gated on Hugging Face) | Set `segmentation.checkpoint_dir` to the directory of `sam3.pt`. |
| librealsense 2.54.2 (or 2.50.0) with its Python bindings, built from source | `l515_camera` | `github.com/IntelRealSense/librealsense` | See `ros2/src/l515_camera/README.md`. |
| Camera calibrations (`T_base_camera` per camera) | `l515_camera`, pose fusion | Site calibration | Set `cameras[].calibration_file`. |
| OWLv2 and SAM3D reconstruction services | `onboard_node` | The lab's HTTP services, via `perception/recognition.py` and `perception/sam3d.py` | Set the URLs and object queries under `onboarding.*`. Set `recognizer_arguments.sam_url` to use the lab's SAM endpoint during onboarding. |
| The Sharpa Dexonomy checkout: commit `05b6fac` with the 33 Sharpa templates and `third_party/mujoco_menagerie/sharpa_wave`, 14.7 MB packed, without the object sets | Grasp-target generation (`mesh_prep`, `dexonomy_generate`, `render_candidates`) | The model repository GayunLam/functional-grasping-checkpoints (public), `dexonomy/dexonomy_sharpa_05b6fac.tar.gz` (pinned revision in `setup_top_pc.sh`) | `grasp_target/setup_top_pc.sh <workspace>` downloads and unpacks it. |
| Dexonomy's environment, the CoACD fork, ACVD | Grasp-target generation | pip, `github.com/JYChen18/CoACD` at `80c4465`, `github.com/valette/ACVD` at `1b464b2` | `grasp_target/setup_top_pc.sh` |
| Object meshes, onboarding outputs, grasp targets | Tracking, `policy_node` (`set_object`), `run_grasp` | Made at run time by the onboarding | `onboarding.output_directory` |
| `robot_settings.yaml` | The low-level PC | git | Copy it from this branch. |

## The MuJoCo test (`evalbench/`)

`evalbench/play.py` plays a checkpoint in CPU MuJoCo 4.2.0 and judges every episode by the training's own success and
failure rules. It is an evaluation tool for the cluster; the robot does not use it.

- **Policy:** the deployed runtime itself (`inference/runtime`). It gets the readings a robot would send and returns the
  commands a robot would receive.
- **Plant** (`scene.py`, `plant.py`): the MuJoCo model that the training simulator's own solver compiled (robot,
  colliders, drives, table), with each episode's object put in. The arm controller's ramp and velocity envelope, the
  hand's MIT drive and the arm's gravity compensation follow the training, at 240 Hz.
- **Contacts** (`contacts.py`): the training's contact law, written into MuJoCo's contacts before each solve: friction
  per pair of surfaces, soft fingertip pads whose torsional friction grows with their compression.
- **Sensing** (`sensing.py`), `--perception`: `gt_noise` (default) is the sensor model the checkpoint records: command and
  reading delays, missed commands, held joints, joint noise, object poses at 30 Hz with delay, bias, jitter and dropout.
  `gt` reads the live state and delivers commands at once.
- **Judge** (`judge.py`): thumb and finger contact, a reference grasp that clears the table, the final grasp held for
  0.2 s, then the lift rows with their cumulative holds. Failures: force limits, the object off the table, 15 s.
- `--randomization training` also draws the gains, frictions, pad stiffness, object mass and table height from the
  ranges the checkpoint records; the default is the nominal plant.

### Run

The start states, objects and targets come from a bundle that is exported once per target set, in the training
environment (Isaac Lab on Newton, the training tree first on the path; the options are at the top of `export.py`):

```bash
PYTHONPATH=<training tree>:. OMNI_KIT_ACCEPT_EULA=Y <training python> evalbench/export.py --out <bundle> \
    --target-set <target set> --starts 64 --headless --device cuda:0 [env.<path>=<value> ...]
```

Playing needs only `env/requirements-runtime.txt` (EGL for `--video`), no GPU:

```bash
python -m evalbench.play --checkpoint model.pt --shape-encoder frozen_shape_encoder_v2_local.pt --bundle <bundle> \
    --block 2 --perception gt_noise --workers 12 --out results.json [--video films/]
```

`results.json` holds the summary and, per episode, the outcome, the last stage reached and the final errors. An episode
of 15 s takes about 6 s on one core. `--block` picks the exploration block to play; compare checkpoints at their best
block.

### Agreement with the training simulator (2026-12-22)

One checkpoint (update 15200, block 0), the same starts in Newton (Isaac Lab) and here, nominal plant:

| Check | Result |
|---|---|
| Success, 38 starts with `gt` | Newton 12, MuJoCo 14 |
| Success, 59 starts with `gt_noise` | Newton 18, MuJoCo 15 |
| The judge on Newton's recorded trajectories (contact forces recomputed here) | 37 of 38 outcomes equal; the other is a force-limit ending |
| Palm and fingertip errors of the judge | equal within 1e-5 (m, rad) |
| Newton's commands replayed for one second, 3 starts | arm within 4e-5 rad, hand joints within 1e-5 rad until fingers touch |

Single episodes differ once contacts begin: MuJoCo finds its own contact points where the training uses Newton's, and
solves in double precision. Compare success rates over many episodes, not single ones.

Not covered: starts with the hand already near or holding the object, and object poses from a simulated camera and
FoundationPose.
