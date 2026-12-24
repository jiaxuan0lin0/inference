"""Preview a calibrated L515 camera or simulate an object on the FR3 workbench."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

from inference.perception.fp_live import load_calibration
from inference.perception.mujoco_camera import (
    DEFAULT_COLOR_INTRINSICS,
    RGBD_CAMERA,
    ColorIntrinsics,
    add_rgbd_camera,
    load_sim_camera,
    rgbd_scene_option,
)
from inference.perception.sam3d import validate_transform

ROOT = Path(__file__).resolve().parents[1]
FR3_XML = ROOT / "third_party/mujoco_menagerie/franka_fr3/fr3.xml"
HAND_XML = ROOT / "assets/sharpa_wave/wave_01/right_sharpa_wave/right_sharpa_wave.xml"
DEFAULT_CALIBRATION = ROOT / "inference/l515_camera.yaml"
SUBSTEPS = 8
HAND_OBJECT_FRICTION = (0.6, 0.02)  # Sliding and torsional coefficients from Dexonomy's grasp evaluation.
GRASP_HOLD_S = 0.2


def load_pose(path: Path, calibration: Path | None = None, *, camera_transform: np.ndarray | None = None) -> np.ndarray:
    record = json.loads(path.read_text())
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(record["quaternion_xyzw"]).as_matrix()
    pose[:3, 3] = record["position_m"]
    if record["frame_id"] == "camera_color_optical_frame":
        if camera_transform is None:
            camera_transform = load_calibration(calibration or DEFAULT_CALIBRATION)
        validate_transform(camera_transform, "T_base_camera")
        pose = camera_transform @ pose
    elif record["frame_id"] != "fr3_link0":
        raise ValueError(f"Unknown pose frame {record['frame_id']!r}")
    validate_transform(pose, "Object pose")
    return pose


def xml_spec(path: Path) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(path))
    for mesh in spec.meshes:
        mesh.file = str(path.parent / spec.meshdir / mesh.file)
    return spec


def add_object_mesh(spec, mesh):
    asset = spec.add_mesh(
        name="sam3d_mesh", uservert=mesh.vertices.ravel(), userface=mesh.faces.ravel(), smoothnormal=True,
    )
    if mesh.visual.kind == "texture":
        material = mesh.visual.material
        image = getattr(material, "baseColorTexture", getattr(material, "image", None))
        if image is None or mesh.visual.uv is None:
            return ""
        pixels = np.asarray(image.convert("RGB"))
        asset.usertexcoord = mesh.visual.uv.ravel()
        asset.userfacetexcoord = mesh.faces.ravel()
    elif mesh.visual.kind == "vertex":
        # MuJoCo uses textures for mesh colors. Each triangle gets a padded tile with its vertex colors.
        tile_size = 5
        cols = int(np.ceil(np.sqrt(len(mesh.faces))))
        rows = (len(mesh.faces) + cols - 1) // cols
        row, col = np.divmod(np.arange(len(mesh.faces)), cols)
        v, u = np.indices((tile_size, tile_size))
        u, v = np.clip((np.stack([u, v]) - 1) / 2, 0, 1)
        norm = np.maximum(u + v, 1)
        weights = np.stack([1 - (u + v) / norm, u / norm, v / norm], axis=-1).astype(np.float32)
        face_colors = mesh.visual.vertex_colors[mesh.faces, :3].astype(np.float32)
        tiles = np.einsum("uvk,fkc->fuvc", weights, face_colors).round().astype(np.uint8)
        pixels = np.zeros((rows * tile_size, cols * tile_size, 3), dtype=np.uint8)
        pixel_tiles = pixels.reshape(rows, tile_size, cols, tile_size, 3).transpose(0, 2, 1, 3, 4)
        pixel_tiles[row, col] = tiles
        xy = tile_size * np.column_stack([col, row])[:, None, :] + [[1.5, 1.5], [3.5, 1.5], [1.5, 3.5]]
        uv = xy / [pixels.shape[1], pixels.shape[0]]
        # MuJoCo uploads raw texture row zero at v=0.
        asset.usertexcoord = uv.ravel()
        asset.userfacetexcoord = np.arange(3 * len(mesh.faces), dtype=np.int32)
    else:
        return ""
    texture = spec.add_texture(
        name="sam3d_colors", type=mujoco.mjtTexture.mjTEXTURE_2D, nchannel=3,
        width=pixels.shape[1], height=pixels.shape[0],
    )
    texture.data = pixels.tobytes()
    material = spec.add_material(name="sam3d_material", rgba=[1, 1, 1, 1])
    material.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = texture.name
    return material.name


def add_scene_object(spec, mesh, pose, mass_kg, collision_meshes, collision_box,
                     hand_object_friction, hand_object_solref, table_object_solref):
    geom = mujoco.mjtGeom
    material = add_object_mesh(spec, mesh)
    obj = spec.worldbody.add_body(
        name="object", pos=pose[:3, 3], quat=Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True),
    )
    obj.add_freejoint(name="object_free")
    collision_enabled = int(not collision_meshes and collision_box is None)
    obj.add_geom(
        name="tracked_object", type=geom.mjGEOM_MESH, meshname="sam3d_mesh", mass=mass_kg * collision_enabled,
        contype=collision_enabled, conaffinity=collision_enabled,
        material=material, rgba=[1, 1, 1, 1] if material else [0.75, 0.77, 0.81, 1],
        friction=[0.7, 0.005, 0.0002],
    )
    if collision_box is not None:
        extents, box_pose = collision_box
        validate_transform(box_pose, "Collision box pose")
        obj.add_geom(name="object_collision_box", type=geom.mjGEOM_BOX,
                     size=extents / 2, pos=box_pose[:3, 3],
                     quat=Rotation.from_matrix(box_pose[:3, :3]).as_quat(scalar_first=True),
                     mass=mass_kg, group=4, friction=[0.7, 0.005, 0.0002])
    if collision_meshes:
        volumes = np.asarray([part.volume for part in collision_meshes])
        if not np.isfinite(volumes).all() or np.any(volumes <= 0):
            raise ValueError("Collision parts must be closed meshes with positive volume")
        for index, (part, fraction) in enumerate(zip(collision_meshes, volumes / volumes.sum(), strict=True)):
            name = f"object_collision_{index}"
            spec.add_mesh(name=name, uservert=part.vertices.ravel(), userface=part.faces.ravel())
            obj.add_geom(name=name, type=geom.mjGEOM_MESH, meshname=name, mass=mass_kg * fraction,
                         group=4, friction=[0.7, 0.005, 0.0002])
    # Specify the hand/object pairs directly so the XML's default geom friction cannot override them.
    sliding, torsional = hand_object_friction
    object_colliders = [item.name for item in obj.geoms if item.contype or item.conaffinity]
    for collider in object_colliders:
        # A rigid table needs a faster normal response than the default soft contact.
        spec.add_pair(geomname1="table", geomname2=collider, condim=3,
                      friction=[1, 1, 0.005, 0.0002, 0.0002],
                      solref=table_object_solref, solimp=[0.95, 0.99, 0.001, 0.5, 2])
    for index, item in enumerate(spec.body("right_hand_C_MC").find_all(mujoco.mjtObj.mjOBJ_GEOM)):
        if not (item.contype or item.conaffinity):
            continue
        if not item.name:
            item.name = f"sharpa_collider_{index}"
        for collider in object_colliders:
            spec.add_pair(geomname1=item.name, geomname2=collider, condim=4,
                          friction=[sliding, sliding, torsional, 0, 0], solref=hand_object_solref)
    for axis, color in zip(np.eye(3), ([1, 0.2, 0.2, 1], [0.3, 1, 0.3, 1], [0.3, 0.6, 1, 1]), strict=True):
        obj.add_geom(
            type=geom.mjGEOM_CAPSULE, fromto=[0, 0, 0, *(axis * 0.065)], size=[0.002, 0, 0],
            rgba=color, mass=0, contype=0, conaffinity=0, group=3,
        )



def build_scene(fr3: Path, mesh: trimesh.Trimesh | None, pose: np.ndarray | None, mass_kg: float, settings: dict,
                camera_transform: np.ndarray | None = None, collision_meshes: tuple[trimesh.Trimesh, ...] = (),
                *, camera_intrinsics: ColorIntrinsics = DEFAULT_COLOR_INTRINSICS,
                hand_object_friction: tuple[float, float] = HAND_OBJECT_FRICTION,
                hand_object_solref: tuple[float, float] = (0.02, 1.0),
                table_object_solref: tuple[float, float] = (0.005, 1.0),
                collision_box: tuple[np.ndarray, np.ndarray] | None = None):
    if collision_meshes and collision_box is not None:
        raise ValueError("Supply either collision meshes or a collision box")
    spec = xml_spec(fr3)
    hand = xml_spec(HAND_XML)
    for key in list(spec.keys):
        if hasattr(spec, "delete"):
            spec.delete(key)
        else:
            key.delete()  # MuJoCo 3.3 deletes elements through the element itself.

    geometry = settings["common"]["geometry"]
    rotation = geometry["mount_rotation_flange_to_palm"]
    translation = geometry["mount_translation_flange_to_palm_m"]
    wrist = spec.body("fr3_link7")
    flange = spec.site("attachment_site").pos
    mount = wrist.add_frame(
        pos=flange + translation,
        quat=Rotation.from_matrix(rotation).as_quat(scalar_first=True),
    )
    mount.attach_body(hand.body("right_hand_C_MC"), "", "")
    with np.load(ROOT / geometry["adapter_file"], allow_pickle=False) as adapter:
        for piece in adapter["pieces"]:
            name = str(piece)
            spec.add_mesh(name=name, uservert=adapter[f"{name}_vertices_link8_m"].ravel(),
                          userface=adapter[f"{name}_triangles"].ravel())
            wrist.add_geom(
                type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, pos=flange,
                rgba=[0.23, 0.25, 0.28, 1], mass=0,
            )

    arm = settings["fr3"]
    fingers = settings["sharpa"]
    for config, keys in (
        (arm, ("stiffness_nm_rad", "damping_nm_s_rad", "torque_limit_nm")),
        (fingers, ("mit_kp_nm_rad", "mit_kd_nm_s_rad", "effort_limit_nm")),
    ):
        actuators = {actuator.target: actuator for actuator in spec.actuators}
        for name, kp, kd, limit in zip(config["joint_names"], *(config[key] for key in keys), strict=True):
            actuator = actuators[name]
            actuator.set_to_position(kp, kv=kd)
            actuator.forcelimited = True
            actuator.forcerange = [-limit, limit]
    for name, armature in zip(fingers["joint_names"], settings["sim_only"]["sharpa"]["armature_kg_m2"], strict=True):
        joint = spec.joint(name)
        joint.armature = armature
        joint.damping = np.zeros_like(joint.damping)
    spec.option.timestep = 1.0 / (60 * SUBSTEPS)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    if hasattr(mujoco.mjtEnableBit, "mjENBL_MULTICCD"):
        spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)

    geom = mujoco.mjtGeom
    spec.worldbody.add_light(pos=[0.4, -0.45, 1.25], dir=[0, 0.35, -1])
    table_bounds = np.asarray([geometry["table_box_x_m"], geometry["table_box_y_m"]])
    table_center = table_bounds.mean(axis=1) - np.asarray(geometry["base_position_m"])[:2]
    table_half_size = np.diff(table_bounds, axis=1).ravel() / 2
    half_thickness = geometry["table_box_thickness_m"] / 2
    table_top = geometry["table_top_z_m"] - geometry["base_position_m"][2]
    spec.worldbody.add_geom(
        name="table", type=geom.mjGEOM_BOX, pos=[*table_center, table_top - half_thickness],
        size=[*table_half_size, half_thickness], rgba=[0.27, 0.30, 0.33, 1],
    )
    if camera_transform is not None:
        add_rgbd_camera(spec, camera_transform, camera_intrinsics)
    if mesh is not None:
        add_scene_object(
            spec, mesh, pose, mass_kg, collision_meshes, collision_box,
            hand_object_friction, hand_object_solref, table_object_solref,
        )

    model = spec.compile()
    data = mujoco.MjData(model)
    joints = [model.joint(name) for name in arm["joint_names"] + fingers["joint_names"]]
    q_indices = np.array([joint.qposadr.item() for joint in joints])
    dq_indices = np.array([joint.dofadr.item() for joint in joints])
    actuator_for_joint = {row[0]: i for i, row in enumerate(model.actuator_trnid)}
    controls = np.array([actuator_for_joint[joint.id] for joint in joints])
    data.qpos[q_indices[:7]] = arm["start"]["home_rad"]
    data.ctrl[controls] = data.qpos[q_indices]
    mujoco.mj_forward(model, data)
    return model, data, q_indices, dq_indices, controls


def hover_start(model, data, q_indices, dq_indices, settings) -> bool:
    """Settle the object, then place the open hand in the policy's hover region."""
    from scipy.optimize import least_squares

    settled = mujoco.MjData(model)
    settled.qpos[:] = data.qpos
    settled.ctrl[:] = data.ctrl
    mujoco.mj_forward(model, settled)
    arm = dq_indices[:7]
    for _ in range(round(2 / model.opt.timestep)):
        settled.qfrc_applied[arm] = settled.qfrc_bias[arm]
        mujoco.mj_step(model, settled)
    home = data.qpos[q_indices[:7]].copy()
    data.qpos[:] = settled.qpos
    data.qpos[q_indices[:7]] = home
    mujoco.mj_forward(model, data)

    palm = model.body("right_hand_C_MC").id
    orientation = Rotation.from_quat(data.xquat[palm], scalar_first=True)
    xy = np.clip(data.body("object").xpos[:2] - [0.11, 0], [0.25, -0.25], [0.65, 0.25])
    limits = np.asarray(settings["fr3"]["joint_limits_rad"])
    table = model.geom("table").id
    table_top = model.geom_pos[table, 2] + model.geom_size[table, 2]
    obj = model.body("object").id

    def residual(arm_q, target):
        data.qpos[q_indices[:7]] = arm_q
        mujoco.mj_kinematics(model, data)
        rotation = Rotation.from_quat(data.xquat[palm], scalar_first=True)
        return np.r_[data.xpos[palm] - target, 0.1 * (orientation * rotation.inv()).as_rotvec()]

    for height in (0.29, 0.34, 0.39):
        target = np.r_[xy, table_top + height]
        fit = least_squares(residual, home, args=(target,), bounds=limits.T, max_nfev=120)
        error = residual(fit.x, target)
        if np.linalg.norm(error[:3]) > 0.003 or np.linalg.norm(error[3:]) > 0.005:
            continue
        mujoco.mj_forward(model, data)
        if all(contact.dist >= -0.0001 or set(model.geom_bodyid[contact.geom]) == {0, obj}
               for contact in data.contact):
            return True
    data.qpos[q_indices[:7]] = home
    mujoco.mj_forward(model, data)
    return False


class GraspHold:
    """Detect an uninterrupted hold inside the lift-height band, at physics rate."""

    def __init__(self, model, lift_band):
        self.object = model.body("object").id
        self.table = model.geom("table").id
        hand_bodies = {model.body("right_hand_C_MC").id}
        for body, parent in enumerate(model.body_parentid):
            if parent in hand_bodies:
                hand_bodies.add(body)
        self.hand_geoms = {geom for geom, body in enumerate(model.geom_bodyid) if body in hand_bodies}
        self.object_geoms = {geom for geom, body in enumerate(model.geom_bodyid) if body == self.object}
        self.lift_low, self.lift_high = lift_band
        self.dt = model.opt.timestep
        self.required_steps = math.ceil(GRASP_HOLD_S / self.dt - 1e-9)
        self.steps = 0
        self.force = np.zeros(6)

    @property
    def successful(self) -> bool:
        return self.steps >= self.required_steps

    def update(self, model, data) -> None:
        if not self.successful:
            self.steps = self.steps + 1 if self._is_held(model, data) else 0

    def _is_held(self, model, data) -> bool:
        if not self.lift_low <= data.xpos[self.object, 2] <= self.lift_high:
            return False
        hand_contact = False
        for index, contact in enumerate(data.contact):
            a, b = contact.geom
            if a in self.object_geoms:
                other = b
            elif b in self.object_geoms:
                other = a
            else:
                continue
            if other != self.table and other not in self.hand_geoms:
                continue
            mujoco.mj_contactForce(model, data, index, self.force)
            if self.force[0] > 0.01:
                if other == self.table:
                    return False
                hand_contact = True
        return hand_contact


def workspace_bounds(settings) -> np.ndarray:
    geometry = settings["common"]["geometry"]
    # AdjustOnTable ends the episode at the expanded workspace boundary or 5 mm below the table.
    bounds = np.asarray([geometry["out_of_bounds_x_m"], geometry["out_of_bounds_y_m"],
                         [geometry["table_top_z_m"] - 0.005, np.inf]])
    return (bounds - np.asarray(geometry["base_position_m"])[:, None]).T


def step_robot(model, data, dq_indices, controls, previous_arm, arm_target, hand_target, hand_torque,
               *, object_bounds=None, hold: GraspHold | None = None) -> bool:
    """Track the arm ramp and apply the hand's effort limit to its full MIT command."""
    arm = controls[:7]
    hand = controls[7:]
    arm_rate = (arm_target - previous_arm) / (SUBSTEPS * model.opt.timestep)
    velocity_feedback = -model.actuator_biasprm[arm, 2]
    arm_feedforward = velocity_feedback * arm_rate / model.actuator_gainprm[arm, 0]
    data.ctrl[hand] = hand_target + hand_torque / model.actuator_gainprm[hand, 0]
    object_position = data.body("object").xpos
    for tick in range(SUBSTEPS):
        position = previous_arm + ((tick + 1) / SUBSTEPS) * (arm_target - previous_arm)
        data.ctrl[arm] = position + arm_feedforward
        data.qfrc_applied[dq_indices[:7]] = data.qfrc_bias[dq_indices[:7]]
        mujoco.mj_step(model, data)
        if object_bounds is not None:
            low, high = object_bounds
            if np.any(object_position < low) or np.any(object_position > high):
                return False
        if hold is not None:
            hold.update(model, data)
            if hold.successful:
                break
    return True


def read_sim(data, q_indices, dq_indices):
    from inference.runtime import Reading

    q, dq = data.qpos[q_indices], data.qvel[dq_indices]
    obj = data.body("object")
    return Reading(
        arm_q=q[:7], arm_dq=dq[:7], hand_q=q[7:], hand_dq=dq[7:],
        object_pose=np.r_[obj.xpos, obj.xquat[[1, 2, 3, 0]]], object_age_s=0.0,
    )


def start_policy(args, data, q_indices, dq_indices, pose):
    from inference.runtime import TaskSpec
    from inference.zmq_io.policy_server import load_config, make_runtime

    _, policy = load_config(args.policy_config)
    runtime = make_runtime(policy, hold=False)
    runtime.set_object(str(args.policy_mesh or args.mesh))
    if args.grasp_targets is not None:
        from inference.zmq_io.run_grasp import candidate

        chosen = candidate(args.grasp_targets.resolve(), args.grasp_label)
        if Path(chosen.pop("mesh_path")).resolve() != args.mesh.resolve():
            raise ValueError("The selected grasp was generated for a different mesh")
        task = TaskSpec(**chosen, lift_height_m=args.lift_height_m)
        runtime.reset(task, read_sim(data, q_indices, dq_indices))
        return runtime

    # Use a test target on the near side of the object. This exercises the deployed policy in the simulation.
    hand = data.body("right_hand_C_MC")
    world_rotation = Rotation.from_quat(hand.xquat, scalar_first=True)
    object_rotation = Rotation.from_matrix(pose[:3, :3])
    task = TaskSpec(
        palm_position_object=object_rotation.inv().apply([-0.09, 0.0, 0.03]),
        palm_quaternion_object=(object_rotation.inv() * world_rotation).as_quat(),
        hand_q_target=np.full(22, 0.4),
        lift_height_m=args.lift_height_m,
    )
    runtime.reset(task, read_sim(data, q_indices, dq_indices))
    return runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, help="Object mesh. Optional for a camera preview")
    parser.add_argument("--pose", type=Path, help="FoundationPose JSON with position_m and quaternion_xyzw")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION,
                        help="L515 calibration YAML (default: inference/l515_camera.yaml)")
    parser.add_argument("--mass-g", type=float, default=1000, help="Object mass in grams, from 100 to 3000")
    parser.add_argument("--collision-mesh-dir", type=Path, help="Convex OBJ collision parts in the original metric mesh frame")
    parser.add_argument("--hand-object-friction", nargs=2, type=float, metavar=("SLIDING", "TORSIONAL"),
                        default=HAND_OBJECT_FRICTION, help="Hand/object sliding and torsional friction (default 0.6 0.02)")
    parser.add_argument("--fr3-xml", type=Path, default=FR3_XML)
    parser.add_argument("--policy-smoke", action="store_true", help="Drive the simulated joints with the trained policy")
    parser.add_argument("--grasp-targets", type=Path, help="Run a selected grasp from targets.npz in MuJoCo")
    parser.add_argument("--grasp-label", type=int, help="Label from the grasp candidate preview")
    parser.add_argument("--lift-height-m", type=float, default=0.30,
                        help="Commanded object-center height above the base (0.25 to 0.35 m)")
    parser.add_argument("--start-mode", choices=("home", "hover"),
                        help="Initial arm pose (default: hover for a selected grasp, home otherwise)")
    parser.add_argument("--policy-config", type=Path, default=ROOT / "inference/zmq_io/config.yaml")
    parser.add_argument("--policy-mesh", type=Path, help="A watertight mesh in the same object frame for shape encoding")
    parser.add_argument("--track-camera", action="store_true", help="Track the object using one simulated RGB-D camera")
    parser.add_argument("--tracking-mesh", type=Path, help="A lower-poly copy in the same frame for FoundationPose")
    parser.add_argument("--tracking-image", type=Path, help="Save the last image from the FoundationPose camera")
    parser.add_argument("--policy-host", help="Drive the simulation from a ZeroMQ policy server using tracked poses")
    parser.add_argument("--duration-s", type=float, default=0, help="Simulated time, 0 runs until the viewer closes")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--render", type=Path, help="Save a rendering of the initial pose")
    parser.add_argument("--render-camera", type=Path,
                        help="Save the initial calibrated L515 RGB view. Runs only the preview unless a simulation is requested")
    args = parser.parse_args()
    if not 100 <= args.mass_g <= 3000:
        parser.error("--mass-g must be between 100 and 3000")
    if not all(np.isfinite(value) and value >= 0 for value in args.hand_object_friction):
        parser.error("--hand-object-friction requires finite nonnegative coefficients")
    if not np.isfinite(args.duration_s) or args.duration_s < 0:
        parser.error("--duration-s must be finite and nonnegative")
    if (args.grasp_targets is None) != (args.grasp_label is None):
        parser.error("--grasp-targets and --grasp-label must be supplied together")
    if args.policy_smoke and args.grasp_targets is not None:
        parser.error("Choose a grasp or use --policy-smoke")
    run_policy = args.policy_smoke or args.grasp_targets is not None
    if args.track_camera and run_policy:
        parser.error("Use --policy-host to run the policy with the camera tracker")
    if args.policy_host and not args.track_camera:
        parser.error("--policy-host requires --track-camera")
    preview_only = bool(args.render_camera and not (args.track_camera or run_policy or args.duration_s))
    if args.headless and not (preview_only or args.duration_s):
        parser.error("--duration-s must be positive for a headless simulation")
    if (args.mesh is None) != (args.pose is None):
        parser.error("--mesh and --pose must be supplied together")
    if args.mesh is None and (not preview_only or args.start_mode == "hover" or args.collision_mesh_dir):
        parser.error("--mesh and --pose are required except for a standalone camera preview")

    camera_transform, color = None, DEFAULT_COLOR_INTRINSICS
    if args.track_camera or args.render_camera:
        try:
            camera_transform, color = load_sim_camera(args.calibration)
        except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
            parser.error(f"{args.calibration}: {exc}")
    pose = load_pose(args.pose, args.calibration, camera_transform=camera_transform) if args.pose else None
    mesh = trimesh.load(args.mesh, force="mesh", process=False) if args.mesh else None
    collision_meshes = ()
    if args.collision_mesh_dir is not None:
        paths = sorted(args.collision_mesh_dir.glob("*.obj"))
        if not paths:
            parser.error("--collision-mesh-dir needs at least one convex OBJ")
        collision_meshes = tuple(trimesh.load(path, force="mesh") for path in paths)
    settings = yaml.safe_load((ROOT / "inference/robot_settings.yaml").read_text())
    lift_band = settings["common"]["lift"]["target_height_above_base_range_m"]
    if not lift_band[0] <= args.lift_height_m <= lift_band[1]:
        parser.error(f"--lift-height-m must be between {lift_band[0]:g} and {lift_band[1]:g}")
    model, data, q_indices, dq_indices, controls = build_scene(
        args.fr3_xml.resolve(), mesh, pose, args.mass_g / 1000, settings, camera_transform, collision_meshes,
        camera_intrinsics=color, hand_object_friction=tuple(args.hand_object_friction),
    )
    if mesh is not None:
        obj = model.body("object")
        initial = np.array(data.body("object").xpos)
        print(f"SAM3D visual mesh {model.mesh('sam3d_mesh').facenum.item():,} faces | object mass {obj.mass.item() * 1000:.0f} g | "
              f"initial FR3 base position {initial.round(4).tolist()} m", flush=True)
    if args.start_mode == "hover" or (args.start_mode is None and args.grasp_targets is not None):
        started_in_hover = hover_start(model, data, q_indices, dq_indices, settings)
        data.ctrl[controls] = data.qpos[q_indices]
        initial = data.body("object").xpos.copy()
        print(f"Arm start: {'collision-checked hover' if started_in_hover else 'home fallback'}", flush=True)

    camera = mujoco.MjvCamera()
    camera.lookat = [0.31, 0.0, 0.30]
    camera.distance = 1.47
    camera.azimuth = 125
    camera.elevation = -30
    if args.render:
        from PIL import Image

        with mujoco.Renderer(model, height=480, width=640) as renderer:
            renderer.update_scene(data, camera=camera)
            Image.fromarray(renderer.render()).save(args.render)
    if args.render_camera:
        from PIL import Image

        with mujoco.Renderer(model, height=color.height, width=color.width) as renderer:
            renderer.update_scene(data, camera=RGBD_CAMERA, scene_option=rgbd_scene_option())
            Image.fromarray(renderer.render()).save(args.render_camera)
        print(f"Saved {color.width}x{color.height} L515 preview to {args.render_camera}", flush=True)
    if preview_only:
        return

    runtime = start_policy(args, data, q_indices, dq_indices, pose) if run_policy else None
    object_bounds = workspace_bounds(settings) if run_policy else None
    hold = GraspHold(model, lift_band) if args.grasp_targets is not None else None
    arm_start = data.qpos[q_indices[:7]].copy()
    policy_steps = 0
    peak_contacts = 0
    peak_object_z = float(initial[2])
    arm_target = arm_start.copy()
    hand_target = data.qpos[q_indices[7:]].copy()
    hand_torque = np.zeros_like(hand_target)
    max_arm_change = 0.0
    tracker = None
    link = None
    hand_commands, arm_commands, published_poses = 0, 0, 0

    def advance():
        nonlocal arm_target, hand_target, hand_torque, max_arm_change, peak_contacts, peak_object_z, policy_steps
        nonlocal hand_commands, arm_commands, published_poses
        previous_target = arm_target
        if runtime is not None:
            command = runtime.step(read_sim(data, q_indices, dq_indices))
            arm_target = command.arm_q_target
            hand_target, hand_torque = command.hand_q_target, command.hand_tau_ff
            policy_steps += 1
        if link is not None:
            arm_message = link.take_arm_target()
            hand_message = link.take_hand_command()
            if arm_message is not None:
                arm_target = np.asarray(arm_message["q_target"])
                arm_commands += 1
            if hand_message is not None:
                hand_target = np.asarray(hand_message["q"])
                hand_torque = np.asarray(hand_message["tau_ff"])
                hand_commands += 1
        in_bounds = step_robot(model, data, dq_indices, controls, previous_target, arm_target, hand_target,
                               hand_torque, object_bounds=object_bounds, hold=hold)
        peak_contacts = max(peak_contacts, data.ncon)
        peak_object_z = max(peak_object_z, float(data.body("object").xpos[2]))
        max_arm_change = max(max_arm_change, np.linalg.norm(data.qpos[q_indices[:7]] - arm_start))
        if link is not None:
            q, dq = data.qpos[q_indices], data.qvel[dq_indices]
            link.publish_arm_state(q[:7], dq[:7])
            link.publish_hand_state(q[7:], dq[7:])
        if tracker is not None and data.time + model.opt.timestep / 2 >= tracker.next_frame:
            stamp = time.time()
            tracker.step(data)
            if link is not None and tracker.pose_base is not None:
                link.state.send_multipart(protocol.message(protocol.OBJECT_POSE, {
                    "stamp": stamp, "pose": tracker.pose_base,
                }))
                published_poses += 1
        if not in_bounds:
            return "Episode ended: object left the workspace"
        if hold is not None and hold.successful:
            return f"Episode ended: success after a {GRASP_HOLD_S:g} s hold"
        return None

    end = args.duration_s or float("inf")
    with ExitStack() as stack:
        if args.track_camera:
            from inference.perception.mujoco_tracking import SimCameraTracker

            tracker = stack.enter_context(SimCameraTracker(
                model, data, args.tracking_mesh or args.mesh, camera_transform, color=color, display=not args.headless,
                output=args.tracking_image,
            ))
        if args.policy_host:
            from inference.zmq_io import protocol
            from inference.zmq_io.robot_client import RobotLink

            link = RobotLink(args.policy_host)
            stack.callback(link.close)
            print(f"MuJoCo publishes simulated joint states and camera-tracked poses to {args.policy_host}", flush=True)
        if args.headless:
            while data.time + model.opt.timestep / 2 < end:
                tick = time.monotonic()
                ending = advance()
                if ending is not None:
                    print(ending, flush=True)
                    break
                if link is not None:
                    time.sleep(max(0.0, 1 / 60 - (time.monotonic() - tick)))
        else:
            from mujoco.viewer import launch_passive

            viewer = stack.enter_context(launch_passive(model, data))
            with viewer.lock():
                viewer.cam.lookat[:] = camera.lookat
                viewer.cam.distance = camera.distance
                viewer.cam.azimuth = camera.azimuth
                viewer.cam.elevation = camera.elevation
            while viewer.is_running() and data.time + model.opt.timestep / 2 < end:
                tick = time.monotonic()
                with viewer.lock():
                    ending = advance()
                viewer.sync()
                if ending is not None:
                    print(ending, flush=True)
                    break
                time.sleep(max(0.0, 1 / 60 - (time.monotonic() - tick)))
        if tracker is not None:
            tracker.report()
        if link is not None:
            print(f"Policy link | {published_poses} tracked poses | {arm_commands} arm and {hand_commands} hand updates",
                  flush=True)

    final = data.body("object").xpos
    if not np.isfinite(data.qpos).all() or any(stat.number for stat in data.warning):
        raise RuntimeError("MuJoCo reported a simulation warning or a non-finite state")
    print(
        f"Simulated {data.time:.2f} s | {policy_steps} policy steps | peak contacts {peak_contacts} | "
        f"arm joint displacement {max_arm_change:.3f} rad | peak object rise {(peak_object_z - initial[2])*1000:.0f} mm | "
        f"final object position {final.round(4).tolist()} m",
        flush=True,
    )


if __name__ == "__main__":
    main()
