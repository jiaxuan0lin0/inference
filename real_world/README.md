# FR3 and Sharpa Wave grasp control

Run `./real_world/book_twin.py --object "mug"` to open the live RGB and MuJoCo preview for a named object.
Omit `--object` to use the picker. For a new name, place the object in the L515 view. The first run detects it,
segments it with SAM, reconstructs its mesh with SAM3D and generates grasp targets with the laptop's Sharpa
Dexonomy setup. Generation stops at ten refined grasps or when templates run out. It skips simulation rollouts.
The preview and the policy use the refined hand pose. Add `--fast-preview` for a display-only session.
Successful targets are cached by name under `artifacts/live-objects`. For a different instance
with its own targets, supply `--targets PATH/targets.npz`. Press Enter in the live preview to execute.

`grasp_bridge.py` connects the low-level controller's JSON request/reply interface from `remote_policy.py` to the existing grasp policy server. Run it on the low-level PC from the repository root. The controller continues to run the FR3 and Sharpa servo loops, enforce its motion limits, and handle communication loss locally. The repository contains the controller's reference server example. The low-level controller itself is needed on the robot PC.

## Laptop workflow with ten candidates

The session reads the existing `grasp_targets` settings from `~/grasp_config.yaml` when that file exists, otherwise from the [bringup configuration](../inference/ros2/src/bringup/config/inference.yaml). To use an existing config elsewhere, pass `--grasp-config`. The [grasp generation setup](../inference/grasp_target/README.md) describes the Dexonomy and Isaac Lab environments. Use the physical L515 calibration and synchronize the laptop and low-level PC clocks. Start the low-level controller with the physical FR3 IP when assigned. After the controller's commissioning checks, run the bridge on that PC with the laptop's LAN IP.

```bash
python -m real_world.grasp_bridge --policy-host LAPTOP_IP --execute
```

On the laptop, run from the repository root. Both the policy server and live tracker are started by the session. The default camera calibration is [`inference/l515_camera.yaml`](../inference/l515_camera.yaml). Use `--calibration` to select another calibration. `--object` scans one object using the configured OWLv2, SAM, and SAM3D services. Use `--mesh OBJECT.glb` to generate from an existing metric mesh, or `--targets DIR/targets.npz` to reuse generated grasps.

```bash
.venv/bin/python -m real_world.run_session --object book --external-pick \
  --output artifacts/real-book
```

Select the object in the FoundationPose window to start pose tracking. The session previews ten distinct candidates labelled `0` through `9` and prints an example pick command using the current preview. Keep that terminal open. From a second terminal on the laptop, run the printed command and replace `3` with your selected label.

```bash
.venv/bin/python -m inference.zmq_io.run_grasp pick \
  --preview artifacts/real-book/preview-01/candidates.json --label 3
```

The pick checks the live session, joint feedback, and calibrated object pose. If the object moves more than 2 cm or 10°, use the new preview and command printed by the first terminal. Ctrl+C stops a running session or cancels a pick. The session reports an error if fewer than ten grasps are available. Omit `--external-pick` to enter the label directly in the first terminal.

## Live MuJoCo workbench

Start the workbench on the policy PC with the calibrated L515, the [MuJoCo setup](../README.md#track-a-reconstructed-object-in-mujoco), and existing book targets or another target file.

```bash
.venv/bin/python -m real_world.run_session --targets DIR/targets.npz --mujoco-ui \
  --grasp-count 6 --output artifacts/real-grasp-workbench
```

The left pane shows live L515 RGB. The right starts at the same calibrated camera viewpoint and mirrors the tracked object and available FR3 and Sharpa joint feedback. Select the object in the FoundationPose window to show the tracked mesh and the selected grasp in MuJoCo. Use **Orbit** or **Close-up** to inspect the turquoise target hand. Change the count up to the number of rows in `targets.npz`. The session also accepts `--mesh` or `--object` to generate targets.

For physical execution, start the tested JSON reference endpoint in grasp-policy mode on the controller PC. Use the bind address already configured on the controller and the policy PC's LAN address. This mode uses the same `arm_q`, `arm_dq`, `hand_q`, and `hand_tau_ff` reply fields.

```bash
python -m real_world.remote_policy --bind tcp://127.0.0.1:5554 \
  --grasp-policy-host POLICY_PC_IP --execute
```

Choose **Execute on robot** and confirm the selected candidate. The session checks tracking and joint feedback again before the policy starts. If the object moves while you confirm, review the updated preview and confirm again. Use **Cancel robot grasp** to request cancellation of the physical episode.

## Bring up the link manually

Use the same object mesh and `targets.npz` candidate as in the simulation. Live FoundationPose publishes the pose in the physical FR3 base frame. If you use a lower-poly tracking mesh, keep it in the grasp mesh's metric frame. Use the physical camera's `T_base_camera` calibration and synchronize the policy, robot, and perception clocks. Start the physical robot from a verified start pose. The MuJoCo launcher can place the simulated robot at a computed hover start.

```bash
# Policy PC, in the runtime environment. Add --hold for an initial link check.
python -m inference.zmq_io.policy_server

# Perception PC, in the FoundationPose environment
python -m inference.perception.fp_viewer --mesh OBJECT.glb --calibration inference/l515_camera.yaml --policy-host POLICY_PC

# Low-level PC, with numpy, pyzmq, msgpack and PyYAML available
python -m real_world.grasp_bridge --policy-host POLICY_PC
```

Point the controller's JSON remote-policy client at `tcp://127.0.0.1:5554` when it runs on the same PC as the bridge. Configure the physical robot's IP in its low-level controller when assigned. `--policy-host` is the address of the policy PC. Use `--bind` to change the bridge's listening endpoint and `--policy-config` to match the policy server configuration.

Initially the bridge forwards live robot state and replies with measured positions and zero hand feedforward. Check that `arm_state`, `hand_state`, and `object_pose` are arriving with `status` below. Once the controller's joint order, payload and gains, timeout behavior, and e-stop have been checked, restart the bridge with `--execute` to forward policy targets. Start each grasp after the controller starts exchanging state.

```bash
python -m inference.zmq_io.run_grasp --host POLICY_PC status
python -m inference.zmq_io.run_grasp --host POLICY_PC pick --targets DIR/targets.npz --label 3
python -m inference.zmq_io.run_grasp --host POLICY_PC cancel
```

## Controller interface

The client sends `elapsed_time` in seconds, optionally a `session_id`, `arm_state.position` (7 radians), and `hand_state.angles` (22 radians), ordered as in [robot_settings.yaml](../inference/robot_settings.yaml). Include `velocity` or `velocities` inside each joint-state object for measured rad/s. If omitted, the bridge estimates velocity from consecutive positions using `elapsed_time` and needs two samples before publishing state. Send fresh samples at 240 Hz or faster. The bridge uses local receipt time for the measurement stamp.

The reply keeps the four fields in `remote_policy.py`. `arm_q` goes to the controller's FR3 joint-position target path, and `arm_dq` is `null` so the controller supplies its own interpolation. `hand_q` and `hand_tau_ff` go to the Sharpa MIT command with zero velocity target. See the [robot settings](../inference/ROBOT_SETTINGS.md) for the expected low-level interpolation, gains, payload and joint order.

The bridge matches the arm target, hand command and diagnostics by sequence number and timestamp. It keeps fresh partial steps when the three sockets deliver them at different times. Every two seconds of controller traffic, the terminal reports the reply rate, longest request gap and reply counts by reason. `policy` counts replies carrying an accepted target, including repeats between policy steps. `policy_hold` counts replies repeating the held target while the object pose is older than the training range. `awaiting_step` means the bridge is waiting for its first complete step. `stale_command` identifies an expired command.

The bridge checks commanded positions and hand feedforward against their configured limits. The policy server judges the object pose's age at each policy step, on its own clock. While the pose is older than the training range (`object_age_training_max_s`, 217 ms: the 150 ms delay range plus two camera frames), it does not step the actor and repeats the last command, so the arm targets and the hand feedforward stay as they were and the next pose inside the range continues from them. The bridge returns measured positions with zero hand feedforward only when a command exceeds 100 ms (the policy PC stopped publishing). Continuous book execution resumes on a fresh complete step. Timed episodes require a new start after a timeout. Episode end or controller reconnect also returns the bridge to measured-position replies. A malformed request returns `{"error": "..."}`. The controller must treat an error reply or a missing reply as a communication fault and use its local stop behavior. Removing hand feedforward can release a held object.
