# Real-robot inference: deployment

The trained AdjustOnTable policy on the real FR3 + Sharpa Wave. Two machines are involved:

- **The robot PC** (the top PC). It runs the ROS 2 bringup (`inference/ros2/src/bringup`, `config/inference.yaml`):
  the L515 cameras, perception, the policy node and the grasp-target generation.
- **The low-level PC.** It runs the FR3 and Sharpa controllers with `robot_settings.yaml` (`ROBOT_SETTINGS.md`).

| Part | Code | Notes |
|---|---|---|
| The policy | `runtime/` (ROS-free), `ros2/src/policy_node` | See `runtime/runtime.py` for frames and calibration. |
| Perception | `perception/`, `ros2/src/perception_nodes`, `ros2/src/l515_camera` | |
| Grasp targets of a new object | `grasp_target/` | See `grasp_target/README.md`. |
| The low-level PC's settings | `ROBOT_SETTINGS.md`, `robot_settings.yaml` | Exported from the checkpoint by `tools/export_robot_settings.py`. |
| Checks against Isaac Lab | `tools/capture_isaaclab.py`, `tools/compare_isaaclab.py` | Cluster only. |

The deployed policy is `aot_fr3_padfric/model_4900.pt` (training code `f60ffb863`, checkpoint schema 178),
SAPG block 1. The low-level settings were exported from this checkpoint; the real-robot values equal those of
`model_6000` (only provenance and two simulation-only friction ranges changed).

The vendored `manipulation/` subset and the tracked hand assets are those of training commit `f60ffb863`. This code
runs only checkpoints with the rule-B hand split (schema 172 on): the actor's `hand_split` input is 8 x 22 (the five
increment features, the two hand command-filter states and the joint reading) and the split routes a fixed-unit net
drive through the command filter. Earlier checkpoints such as `model_6000` (schema 171) need the code they were
trained with (commit `da09876`). The head MLP's widths come from the checkpoint (this line trains
[1024, 1024, 512, 512]); the target-position input scale comes from the checkpoint's contract (0.30 m). For another
checkpoint of this line set `policy.checkpoint_path` to its `model_<N>.pt` and `policy.block` to its best SAPG block.

## Files the robot PC needs

Deploy-time code reads no cluster path. Of the robot PC's code paths, only the policy runtime's was run under an audit hook (12-12, model_6000: construction, `set_object`, `reset` and steps). The files it read were:

- the repository's tracked files `assets/fr3_sharpa/fr3_w01_pla_p4_v3_axialnut_adapter.npz`,
  `assets/fr3_sharpa/fr3_sharpa_collision_hulls.npz` and `assets/sharpa_hand_keypoints/hand_keypoints_usd.json`;
- the submodule's `wave_01/right_sharpa_wave/right_sharpa_wave.urdf`;
- the checkpoint, the shape encoder and the object mesh it was given;
- the Python environment's packages.

The other code paths read only files from this repository or the paths set in `inference.yaml`.

| Item | Used by | Source | How to get it |
|---|---|---|---|
| This repository: `inference/`, `manipulation/`, `scripts/functional_grasping/` and the tracked `assets/` (adapter, collision hulls, hand keypoints, `sharpa_floating/*.usda`) | Every node; the policy imports the training code | git | Clone this branch. The nodes need the repository root on `PYTHONPATH`. |
| `assets/sharpa_wave`: the Sharpa URDF, USD and meshes | The policy (hand URDF); `contact_measure` (hand USD) | Git submodule `github.com/sharpa-robotics/sharpa-urdf-usd-xml` at `6eea427` | `git submodule update --init assets/sharpa_wave` |
| The policy checkpoint `aot_fr3_padfric/model_4900.pt` | `policy_node` | Hugging Face `GayunLam/functional-grasping-checkpoints` (public), revision `18799b6b` | The node downloads it into the Hub cache at startup. No login is needed. |
| The frozen v2 shape encoder (`set_object` encodes the object with it) | `policy_node` | Hugging Face, same repository, `shape_encoder/frozen_shape_encoder_v2_local.pt` (1.58 GB), revision `10a162a` | Downloaded at the node's start, like the checkpoint. |
| The training code's Python environment: Isaac Lab's source packages (`isaaclab`, `isaaclab_physx`, `isaaclab_rl`; the policy imports no Isaac Sim module), `rsl_rl`, PyTorch 2.11.0+cu128, `warp-lang`, `tensordict`, `trimesh`, `scipy`, `huggingface_hub` | `policy_node`; `contact_measure` | Setup: the repository README, sections 2 and 3 | Install as for training. The policy node runs the `python3` first on `PATH`. |
| Isaac Sim 6.0.1 (the Kit app) | `contact_measure` in the grasp-target generation | NVIDIA (pip) | The repository README, section 2. |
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

**Status (2026-12-12): not ported to the deployed checkpoint's line yet.** The policy side (`evalbench/policy/`: the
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
