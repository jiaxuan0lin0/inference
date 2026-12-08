# grasp_target

Candidate grasp targets of a new object, generated on the top PC after its onboarding, and the operator's choice of
one of them.

1. `OnboardObject` (perception_nodes/onboard_node) aligns the SAM 3D mesh and, when the alignment is accepted, runs
   `generate_targets` on the aligned mesh (`STAGE_GRASP_TARGETS`). The result carries `targets_path`
   (`<object directory>/grasp_targets/targets.npz`) and `target_count`. A failed or empty generation aborts the action
   with its message and the log path. The measured object pose (the result's pose, FR3 base frame) is kept as
   `object_pose.json` next to the aligned mesh.
2. `ros2 run bringup run_grasp --config inference.yaml --targets <targets_path>` draws one grasp from each of up to 10
   initial templates into `candidates.png` next to the targets, labelled `0..9: <template>`. Each is drawn where it
   would run: the object at its measured pose, the translucent table top at z = 0 of the base frame (so a hand below
   it shows), a red arrow towards the FR3 base, up = base +z. There are two views per grasp, from the robot's side and
   from above at the side. Nothing is filtered: the operator judges.
   - Templates: the ones with the most grasps on this object (`candidates.py`).
   - Grasp per template: the template's medoid in palm position (divided by L) plus palm-normal angle.
3. `ros2 run bringup run_grasp --config inference.yaml --targets <targets_path> --pick <label>` sends `RunGrasp` for
   that grasp. The goal carries:
   - the aligned mesh;
   - the palm pose in the object frame;
   - `hand_q_target` = the grasp's measured `hand_qpos_grasp_rad`;
   - `--lift-height-m`, or by default the configuration's `run_grasp.lift_height_m`.

`generate_targets` runs three stages, each in its own interpreter:

| Stage | Interpreter | Does |
|---|---|---|
| `mesh_prep` | Dexonomy env | MeshProcess-style Dexonomy inputs; the training-style `object.usd` with CoACD convex pieces |
| `dexonomy_generate` | Dexonomy env | The Sharpa Dexonomy's init (33 templates, 5 epochs), GraspADMM (step 100) and MuJoCo eval |
| `contact_measure` | Isaac Lab env | The dataset's squeeze measurement → `hand_qpos_grasp_rad` |

All outputs are in the object frame: the mesh's own frame, origin at its bounding-box centre, metres.

## What the top PC needs

The setup script and Isaac Lab installation are not run here; this is the recipe used on sutai (Ubuntu 24.04.4) and
the cluster.

| Item | Version / source | Install |
|---|---|---|
| Isaac Sim / Isaac Lab | Isaac Sim 6.0.1, Isaac Lab commit `2e44ddb2e` with the repository's dependency patch, PyTorch 2.11.0+cu128, Python 3.12 | The repository README, sections 2 and 3 (`requirements-isaaclab.txt`). PointNet++ (section 4) is not needed here. |
| The Sharpa Dexonomy checkout | The lab's archive: Dexonomy commit `05b6fac` "feat: add Sharpa hand support" with `third_party/mujoco_menagerie/sharpa_wave` ; the private model repository GayunLam/functional-grasping-checkpoints, `dexonomy/dexonomy_sharpa_05b6fac.tar.gz` (14.7 MB; without .git, the object sets, output and BODex) | `setup_top_pc.sh` downloads it (`hf auth login` once). |
| Dexonomy's environment | Python 3.12 venv with torch 2.7.1+cu128, numpy 2.2.6, warp-lang 1.8.1, mujoco 3.3.3, trimesh 4.5.3, hydra-core 1.3.2, usd-core 25.2, qpsolvers 4.8.0, scipy, lxml | `setup_top_pc.sh` |
| CoACD fork | github.com/JYChen18/CoACD `80c4465` (fetches OpenVDB 8.2 at build time) | `setup_top_pc.sh` (`cmake`, target `main`) |
| ACVD | github.com/valette/ACVD `1b464b2` with the system VTK 9.1 | `setup_top_pc.sh` |
| apt packages | build-essential, cmake, git, python3.12-dev / -venv, libeigen3-dev, libtbb-dev, zlib1g-dev, libboost-iostreams-dev, libblosc-dev, libvtk9-dev, libegl1 | `setup_top_pc.sh` (sudo) |

```bash
inference/grasp_target/setup_top_pc.sh <workspace>
```

The script prints the paths for the `grasp_targets` section of `inference/ros2/src/bringup/config/inference.yaml`:
`dexonomy_python`, `dexonomy`, `coacd`, `acvd`. Set the rest by hand:

- `isaaclab_python`: the Isaac Lab environment's interpreter.
- `workers`: Dexonomy's ADMM processes, normally the CPU core count.
- `gpu`.

The generation runs on its own, outside ROS: the interpreters get the repository as their only Python path, because a
sourced ROS 2 workspace's `PYTHONPATH` / `LD_LIBRARY_PATH` would leak into Isaac Lab and Dexonomy.

```bash
<env_dexonomy>/bin/python -m inference.grasp_target.generate_targets --mesh object.obj --name mug --output out \
    --dexonomy <dexonomy_sharpa> --coacd <CoACD>/build/main --acvd <ACVD>/build/bin/ACVD \
    --dexonomy-python <env_dexonomy>/bin/python --isaaclab-python <env_isaaclab>/bin/python --gpu 0 --workers 16
```

## Time and resources

Measured on one 8 cm mug: sutai, RTX 5090 32 GB, 32 CPU processes, 12-08.

| Stage | Time | GPU memory (peak) | RAM (peak, RSS summed over processes) |
|---|---|---|---|
| mesh_prep (MeshProcess + USD) | 22 s | none | 2.4 GB |
| Dexonomy init (33 templates × 5 epochs, 8 processes on the GPU) | 80 s | 7.8 GB | 32.6 GB in the Dexonomy stage |
| GraspADMM (CPU, 32 processes) | 74 s | (in the above) | (in the above) |
| MuJoCo eval | 16 s | none | (in the above) |
| contact_measure (Isaac Lab, including the Kit start) | 24 s | 4.5 GB | 6.5 GB |
| **Total** | **218 s** (225 s in an earlier run) | **7.8 GB** | **32.6 GB** |

- **Output.** 1650 initial grasps, 687 after ADMM, 592 successful grasps (= rows) from 32 of the 33 templates.
- **Rendering.** The candidate image takes about 1 s and 0.4 GB.
- **Fewer CPUs.** GraspADMM time scales with `workers`; the RAM in the Dexonomy stage is about 1 GB per worker plus a
  few GB, and the summed RSS counts shared library pages in every process, so it is an upper bound.
- **GPU sharing.** The tracking (FoundationPose) starts after the onboarding, so the generation has the GPU apart from
  the resident SAM 3 segmentation service.
