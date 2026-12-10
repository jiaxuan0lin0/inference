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

The deployed policy is `aot_fr3_T5_nt/model_7000.pt`, SAPG block 1.
The low-level settings exported from step 7800 also apply to step 7000 because both checkpoints have the same training contract.

## Files the robot PC needs

Deploy-time code reads no cluster path. Of the robot PC's code paths, only the policy runtime's was run under an audit hook (12-08: construction, `set_object`, `reset` and steps). The files it read were:

- the repository's tracked files `assets/fr3_sharpa/fr3_w01_pla_p4_s2_notie_adapter.npz`,
  `assets/fr3_sharpa/fr3_sharpa_collision_hulls.npz` and `assets/sharpa_hand_keypoints/hand_keypoints_usd.json`;
- the submodule's `wave_01/right_sharpa_wave/right_sharpa_wave.urdf`;
- the checkpoint, the shape encoder and the object mesh it was given;
- the Python environment's packages.

The other code paths read only files from this repository or the paths set in `inference.yaml`.

| Item | Used by | Source | How to get it |
|---|---|---|---|
| This repository: `inference/`, `manipulation/`, `scripts/functional_grasping/` and the tracked `assets/` (adapter, collision hulls, hand keypoints, `sharpa_floating/*.usda`) | Every node; the policy imports the training code | git | Clone this branch. The nodes need the repository root on `PYTHONPATH`. |
| `assets/sharpa_wave`: the Sharpa URDF, USD and meshes | The policy (hand URDF); `contact_measure` (hand USD) | Git submodule `github.com/sharpa-robotics/sharpa-urdf-usd-xml` at `6eea427` | `git submodule update --init assets/sharpa_wave` |
| The policy checkpoint `aot_fr3_T5_nt/model_7000.pt` | `policy_node` | Hugging Face `GayunLam/functional-grasping-checkpoints`, revision `42489578` | The node downloads it into the Hub cache at startup. Run `hf auth login` once on the robot PC. |
| The frozen v2 shape encoder (`set_object` encodes the object with it) | `policy_node` | Hugging Face, same repository, `shape_encoder/frozen_shape_encoder_v2_local.pt` (1.58 GB), revision `10a162a` | Downloaded at the node's start, like the checkpoint. |
| The training code's Python environment: Isaac Lab's source packages (`isaaclab`, `isaaclab_physx`, `isaaclab_rl`; the policy imports no Isaac Sim module), `rsl_rl`, PyTorch 2.11.0+cu128, `warp-lang`, `tensordict`, `trimesh`, `scipy`, `huggingface_hub` | `policy_node`; `contact_measure` | Setup: the repository README, sections 2 and 3 | Install as for training. The policy node runs the `python3` first on `PATH`. |
| Isaac Sim 6.0.1 (the Kit app) | `contact_measure` in the grasp-target generation | NVIDIA (pip) | The repository README, section 2. |
| ROS 2 Jazzy and this repository's ROS packages (`inference/ros2/src`: `inference_msgs`, `bringup`, `policy_node`, `perception_nodes`, `l515_camera`) | The bringup | apt; `colcon build` | Build `inference/ros2` with colcon. |
| Isaac ROS FoundationPose 4.x, the NGC `foundationpose` 1.0.1 ONNX models and their TensorRT engines | Tracking | NVIDIA Isaac ROS (apt), NGC | The package's quickstart (engines with trtexec). Set `foundationpose.*` in `inference.yaml`. |
| SAM 3: the `sam3` package in its own venv (torch, numpy < 2), plus `sam3.pt` | Segmentation | Meta's SAM 3 release (the weights are gated on Hugging Face) | Set `segmentation.checkpoint_dir` to the directory of `sam3.pt`. |
| librealsense 2.54.2 (or 2.50.0) with its Python bindings, built from source | `l515_camera` | `github.com/IntelRealSense/librealsense` | See `ros2/src/l515_camera/README.md`. |
| Camera calibrations (`T_base_camera` per camera) | `l515_camera`, pose fusion | Site calibration | Set `cameras[].calibration_file`. |
| OWLv2 and SAM3D reconstruction services | `onboard_node` | The lab's HTTP services, via `perception/recognition.py` and `perception/sam3d.py` | Set the URLs and object queries under `onboarding.*`. Set `recognizer_arguments.sam_url` to use the lab's SAM endpoint during onboarding. |
| The Sharpa Dexonomy checkout: commit `05b6fac` with the 33 Sharpa templates and `third_party/mujoco_menagerie/sharpa_wave`, 14.7 MB packed, without the object sets | Grasp-target generation (`mesh_prep`, `dexonomy_generate`, `render_candidates`) | The private model repository GayunLam/functional-grasping-checkpoints, `dexonomy/dexonomy_sharpa_05b6fac.tar.gz` (pinned revision in `setup_top_pc.sh`) | `grasp_target/setup_top_pc.sh <workspace>` downloads and unpacks it (`hf auth login` once). |
| Dexonomy's environment, the CoACD fork, ACVD | Grasp-target generation | pip, `github.com/JYChen18/CoACD` at `80c4465`, `github.com/valette/ACVD` at `1b464b2` | `grasp_target/setup_top_pc.sh` |
| Object meshes, onboarding outputs, grasp targets | Tracking, `policy_node` (`set_object`), `run_grasp` | Made at run time by the onboarding | `onboarding.output_directory` |
| `robot_settings.yaml` | The low-level PC | git | Copy it from this branch. |
