# Functional grasping inference (FR3 + Sharpa Wave)

Real-robot inference for the AdjustOnTable policy: policy server over ZeroMQ and L515 + FoundationPose perception. The
policy steps in this repository's own C++ core; no training code, simulator or ROS is needed on the robot's PC.

## Setup

```bash
git clone --recursive git@github.com:jiaxuan0lin0/inference.git
cd inference
bash env/setup_env.sh          # policy env: .venv
bash env/setup_fp_env.sh       # perception env: .venv-fp (FoundationPose-TensorRT)
bash env/setup_l515.sh         # librealsense 2.54.2 for the L515
source .venv/bin/activate      # checkpoints: GayunLam/functional-grasping-checkpoints (public, no login)
python env/check_env.py --runtime
```

WSL / L515 / clock setup: [`env/PERCEPTION.md`](env/PERCEPTION.md).

## Onboard a new object

From the repository root, create the perception client environment. It runs mesh alignment on the CPU.

```bash
python3 -m venv .venv-perception
.venv-perception/bin/python -m pip install -r env/requirements-perception.txt
.venv-perception/bin/python -m inference.perception.onboard \
  --data capture.npz --objects mug bottle --output data/onboard-demo \
  --owl-url http://127.0.0.1:4000/owl_detect \
  --sam-url http://127.0.0.1:4000/sam_mask_by_bbox \
  --sam3d-url http://127.0.0.1:4021/sam3d_query
```

The example uses local forwards to running lab services. Use the endpoints for your deployment.
The command accepts TAMP snapshots or an NPZ with `rgb` (uint8 RGB), `depth_m` (aligned float depth in metres),
`K` (3×3 intrinsics) and `T_base_camera` (4×4 camera-to-base transform). For live capture, install the L515 bindings
in the selected environment and replace `--data capture.npz` with `--l515 --calibration camera_0.yaml`.

Check `results.json` for accepted alignments and per-object errors. Each accepted object's `object.obj` and its
material files can go directly into the tracking command below. The corresponding base-frame pose is in
`object_pose.json`. `--fp-url` optionally supplies a FoundationPose registration seed for the depth alignment.

## View FoundationPose tracking

```bash
source .venv-fp/bin/activate
python -m inference.perception.fp_viewer --object mug
```

The viewer opens the L515 preview and tries to find the mug. Press **D** to detect it again, or drag a box around the
object and press **Enter**. Hold the object still during registration, then move it to inspect the Kalman-filtered
pose, tracking FPS, median and p95 tracking time, frame age, and depth agreement. RGB-D feature motion helps
seed the refiner during fast movement and recover after a short occlusion. With `--object`, the viewer keeps
checking locally while OWLv2 and SAM redetect the object. `--redetect-interval` sets the minimum interval
between attempts in seconds (default 0.4). Press **R** to reset or **Q** to quit.

Occlusion: the depth check leaves out the parts of the object behind a nearer surface and counts only what it can
see. A pose that sees through the object to something behind it is rejected. With less than a quarter of the object
visible the pose cannot be verified: nothing is published, the status reads `occluded`, and the track waits for the
object to show again instead of starting a redetection. With `--policy-host` the viewer also reads the robot's
measured joints from the policy server (`--diagnostics-port`). It then knows where the arm and the hand are in the
image, keeps them out of the depth check and out of the depth the refiner reads, and, when the object has left its
last place, looks for it where the hand's motion would have carried it.

The panes beside the camera show the SAM3D mesh and the L515's measured point cloud cropped around the tracked object.
Both share the object-frame XYZ axes and viewing scale. Drag either pane to orbit both views, or right-click to follow
the live orientation. If the tracker loses the object, the last trusted cloud stays visible.
The viewer uses the L515 Short Range preset for close objects and prints the camera's configured minimum depth at
startup. Use `--l515-preset max-range` when you need to track farther away.

Detection uses the lab OWLv2 service on port `4000`. The viewer sends the selected crop to lab SAM and SAM3D on ports
`4000` and `4021`. Supply `--mesh OBJECT.obj` and select the object manually for fully local tracking. With
`--policy-host HOST --calibration CAMERA.yaml`, the viewer publishes accepted poses in the FR3 base frame. Use
`--save-mesh OBJECT.glb` after SAM3D to save the tracked mesh and the initial `OBJECT.pose.json` in the optical frame.

## Preview the L515 view in MuJoCo

The simulator uses [`inference/l515_camera.yaml`](inference/l515_camera.yaml) by default. Its rigid `T_base_camera`
maps the color optical frame (X right, Y down, Z forward) into the FR3 base, with translation in meters. Use
`--calibration CAMERA.yaml` for another camera mounting. Add `color_intrinsics` from the rectified color stream
to match its framing and resolution.
Without intrinsics, the preview uses a 640×360 pinhole camera with a 43.4° vertical field of view.

With the MuJoCo dependencies and FR3 assets set up as below, save the camera's view of the FR3, Sharpa hand, and table:

```bash
MUJOCO_GL=egl .venv-fp/bin/python -m inference.mujoco_sim --render-camera l515_preview.png
```

Add `--mesh OBJECT.glb --pose OBJECT.pose.json` to preview a reconstructed object in the same scene.

## Track a reconstructed object in MuJoCo

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set franka_fr3
source .venv-fp/bin/activate
python -m inference.mujoco_sim --mesh OBJECT.glb --pose OBJECT.pose.json \
  --calibration SIM_CAMERA.yaml --mass-g 1000 --track-camera
```

`SIM_CAMERA.yaml` places the optical frame in the simulated FR3 base using `T_base_camera`. The scene renders the
SAM3D mesh with its original colors and accepts object masses from 100 to 3000 g. FoundationPose receives color and
metric depth from one virtual camera. The simulator supplies the initial segmentation mask, and later tracking uses
the camera frames. For a large reconstruction, supply `--tracking-mesh` with a lower-poly copy in the same frame.
`--collision-mesh-dir` accepts convex OBJ pieces in the original metric mesh frame for collision checking.
Hand-object contacts use the Dexonomy grasp-validation coefficients of 0.6 sliding and 0.02 torsional friction.
Use `--hand-object-friction SLIDING TORSIONAL` to override the pair for a specific material test.
With `--policy-host HOST`, the simulator publishes its joint states and the camera-tracked poses to the policy
server and applies the returned arm and hand commands in MuJoCo. Use `--headless --duration-s 3` for a short check.
Use `--grasp-targets DIR/targets.npz --grasp-label LABEL` with `.venv` to run the selected grasp with the simulated
object pose as the policy input. Selected grasps start after the object settles, with the hand in the policy's
hover region when a collision-free arm pose is available. Use `--start-mode home` to compare against a home start.
The default lift command is 30 cm above the base. `--lift-height-m` accepts 0.25 to 0.35 m. A selected grasp ends
in success after the hand holds the object's center in that height band, clear of the table, for 0.2 seconds.

## Grasp Workbench

Open the desktop workbench from the repository root in the policy environment with Tk and the MuJoCo assets from
the setup above.

```bash
.venv/bin/python -m inference.grasp_ui --targets DIR/targets.npz --count 6
```

The workbench reads `object_pose.json` beside the targets or their mesh. Use `--pose` for a different initial pose.
Camera-frame poses use the default L515 calibration, with `--calibration CAMERA.yaml` available for another mounting.
Set **Grasps to show** and select a row to see that hand configuration on the object. Drag to orbit, scroll to
zoom, or select **Grasp close-up**. The numbered markers indicate the palm position of each candidate.

Launch the [live robot session](real_world/README.md#live-mujoco-workbench) with `--mujoco-ui` to see L515 RGB on
the left and the calibrated MuJoCo digital twin on the right. The same window can send a confirmed grasp to the robot.

## View Point2Pose tracking

```bash
bash env/setup_point2pose.sh
.venv-point2pose/bin/python -m inference.perception.point2pose_live --object shovel
```

Close the FoundationPose viewer before opening Point2Pose so the L515 is available. Replace `shovel` with the object
to find through the OWLv2 and SAM tunnel. For local initialization, omit `--object`, click points on the object and press
**S**. Right-click marks background. The viewer uses the upstream SAM2, BootsTAPIR, and RGB-D pose pipeline. It displays
visible point tracks, the 3D box, and frame timing. Press **R** to reset or **Q** to quit.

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

For the physical FR3 and Sharpa Wave, use the [real robot session](real_world/README.md#laptop-workflow-with-ten-candidates) to generate ten candidates and execute the selected grasp from the laptop.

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
| `inference/runtime/` | `InferenceRuntime`: a checkpoint as a 60 Hz controller |
| `inference/core/` | the C++ core: the policy step, camera frames, depth checks (built with g++ on first use) |
| `inference/zmq_io/` | ZeroMQ protocol, policy server, robot client, operator CLI |
| `inference/perception/` | OWLv2, SAM3D onboarding, live FoundationPose, pose fusion, mesh alignment, segmentation |
| `inference/grasp_target/` | grasp target generation |
| `manipulation/`, `scripts/` | training code (not all of it), used only by `evalbench/export.py`, the settings export and the checks against the simulator |
| `evalbench/` | the MuJoCo test of a checkpoint with the exact or the noisy object pose (`gt` / `gt_noise`), judged by the training's rules ([`inference/README.md`](inference/README.md)) |
| `assets/` | robot assets (`sharpa_wave` is a submodule); FR3 + Sharpa URDF: `assets/fr3_sharpa/urdf/fr3_sharpa_v3_axialnut.urdf` |
| `env/` | environment setup and checks |
| `tests/inference/` | tests |
