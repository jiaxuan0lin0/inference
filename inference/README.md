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

**Status (2026-12-22): does not run on this branch.** It still imports the earlier runtime; its replacement for the current
line follows separately. As of 2026-12-12 it was not ported to the then deployed checkpoint's line either. The policy side (`evalbench/policy/`: the
clipped action map, the actor inputs without the pose age and the reference progress, the family of
`aot_fr3_cumhold_main_r3/model_6000.pt`) is ported, and the policy steps in the MuJoCo plant. The judge still reads the
earlier training line's task state (the lift certificate C, put-backs, the lift windows' verdicts, the direction
condition), which training code `436c133bc` replaced by the cumulative lift hold; it stops at the first tick. The
bundle's robot scene export also carries the no-tie-ears adapter, while this checkpoint trained with the V3 AxialNut
adapter. The text, commands and checks below are those of `model_7000.pt`, which runs on commit `9a3d931` of this
repository.

Our policy, aot_fr3_T5_nt `model_7000.pt`, SAPG block 1, on frozen benchmark episodes in CPU MuJoCo 4.0 (FR3 + Sharpa
Wave, the training's domain randomization), judged by the benchmark's endpoint judge (the formal
success; the native ladder judge alongside). The command path (action delays and misses) is the training's in every
run; the observation tier (`--perception`) sets what the policy reads:

| Tier | What the policy reads |
|---|---|
| `gt` | The live state: joints and object pose, no delay, no noise. |
| `gt_noise` | The training's sensor model: proprioception delay, hand joint reading noise; the object pose in 30 Hz frames with delay and jitter, bias, fit residual, 2.5 % dropout. |
| `fp_oracle_mask` | `gt_noise`, except the object pose and its age: one or two simulated L515 (640 x 360, 0.6 m, elevation 20 deg) -> FoundationPose (registration on the object's mask, then tracking with 1 refiner iteration) -> `perception/pose_fusion.py`. The age is now minus the fused capture stamp, as `runtime/runtime.py` computes it. |

How `fp_oracle_mask` differs from the robot:

- FoundationPose is NVlabs' PyTorch implementation with its published weights; the robot runs Isaac ROS / TensorRT.
- The registration mask is the renderer's object mask (an oracle); the robot uses SAM 3.
- The object is rendered, and given to FoundationPose, untextured in one colour, so a symmetric object's equivalent
  poses cannot be told apart.
- An estimate reaches the fusion after the training's object pose delay; a registration also takes 2.0 s
  (`env/PERCEPTION.md`). A camera re-registers when the fusion asks, as the ROS 2 selector does.
- The episode starts once the fused stream has started on the static start scene.
- The camera placements are fixed (two cameras at azimuth 0 and 150 deg, one camera at 60 deg, around the table
  centre), not chosen for the FR3 scene.

### What it needs

| Item | Source |
|---|---|
| This repository: `evalbench/`, `manipulation/`, `inference/perception/pose_fusion.py`, `assets/` with the `sharpa_wave` submodule | git (`git submodule update --init assets/sharpa_wave`) |
| The data bundle `mujoco_test/` (1.82 GB, 303 files): the T50 manifest and a 6-episode subset (`ids/gate6.ids.jsonl`), the scene exports, the TargetSets with their objects' USD and geometry files, the per-target judge tables, the training's shape and point-token tables. Layout: `evalbench/assets/bundle.py` of the functional_grasping repository; sizes and sha256 in `mujoco_test/FILES.json` | Hugging Face `GayunLam/functional-grasping-checkpoints`, `mujoco_test/`, revision `141298bbd2c8e0e6654aad2ddb6aab375619fe0e` |
| The checkpoint `aot_fr3_T5_nt/model_7000.pt` (sha256 `e7b38e6a...319f`) | Same repository, revision `917985135bc2544a3a7619ae80628d7dade6b7df` |
| Python: the runtime environment (`env/requirements-runtime.txt`, Isaac Lab's source packages) and `mujoco==4.0.0`; EGL for the renders | pip |
| For `fp_oracle_mask`: a checkout of `github.com/NVlabs/FoundationPose` with its two weight folders in `weights/` (the official download in its README; not hosted here) and its Python dependencies (nvdiffrast, kornia, open3d, trimesh, omegaconf, opencv); a CUDA GPU | NVlabs |

The checks below ran with torch 2.11.0+cu128, warp-lang 1.19.0, numpy 2.3.5, scipy 1.18.1, mujoco 4.0.0 on one
RTX 5090; other versions, GPUs or lane counts can change the results numerically.

### Run

```bash
hf download GayunLam/functional-grasping-checkpoints --revision 141298bbd2c8e0e6654aad2ddb6aab375619fe0e --include "mujoco_test/*" --local-dir DATA
hf download GayunLam/functional-grasping-checkpoints aot_fr3_T5_nt/model_7000.pt \
    --revision 917985135bc2544a3a7619ae80628d7dade6b7df --local-dir DATA
export EVALBENCH_DATA=DATA/mujoco_test
bash evalbench/mujoco_test.sh DATA/aot_fr3_T5_nt/model_7000.pt gt_noise runs/gt_noise
FOUNDATIONPOSE=/path/to/FoundationPose CAMERAS=2 bash evalbench/mujoco_test.sh DATA/aot_fr3_T5_nt/model_7000.pt \
    fp_oracle_mask runs/fp2
```

`IDS=all` runs the whole T50 manifest (1,322 targets); `LANES` sets the lanes of the one process. Each episode's
result is a line of `<out>/results.jsonl`; under `fp_oracle_mask` its `compute.notes.perception` holds the pose error
the policy read, the age, the registrations, rejected estimates and the FoundationPose time.

### Checks (2026-12-09)

`gt_noise` on `ids/gate6.ids.jsonl` (6 lanes, one process, model_7000 block 1) from this repository and the bundle
reproduced the functional_grasping branch `exp/eval-fp-observation-20261209` (the benchmark's own tree and data)
bitwise in every result field, and read no file outside this repository, the bundle, the checkpoint and the Python
environment. `fp_oracle_mask` ran with two cameras (2 episodes) and one camera (1 episode).
