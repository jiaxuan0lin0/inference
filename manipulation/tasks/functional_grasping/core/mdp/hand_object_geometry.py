"""The actor's per-step hand-object geometry ``hand_object_geometry``: the token snapshot of shape/point_tokens.py.

At each of the 18 hand keypoints (``assets/sharpa_hand_keypoints/hand_keypoints_usd.json``: a (link, offset) pair in the
USD link frame, in the file's order) ONE Warp kernel per step (after the one of the keypoint links' forward
kinematics) finds the exact 8 nearest points of the object's cloud at
each of three FPS prefixes (2048 / 256 / 32) and stores the 275-column snapshot (the 432 point ids, the keypoints in the
object frame, the palm <- object rotation, the object's registration); the actor's attention readout
(core/rl/model/hand_object_attention.py) rebuilds the 24 tokens per keypoint from it, in the rollout and in the PPO update
alike, and its 126 outputs are the actor's local-geometry input.

The critic's copy ``hand_object_geometry_true`` (user 11-20/21, "全部都加上这个仿真几何") is the same snapshot of the
simulated state: the same term with ``measured=False`` - the same keypoints, kinematics, kernels, registration and
resident token table - reading the articulation's joint positions and palm link pose and the object's root pose at the
current tick (sensor_model.robot_state / object_pose_w with ``measured=False``: no delay, reading noise, estimator error,
frame hold, dropout, outage or re-registration; no sensor-model state). The critic reads it through its own attention
readout (separate weights, the critic's optimizer group); the actor never reads it. With every sensing error at zero
the two snapshots are bit-identical (the measured readings are the simulated state).

Poses: :func:`geometry_pose_reading` is the one place the keypoint links', the palm's and the object's world poses are
read, as the real robot has them (user 11-20, like every actor input of the sensing line): the object pose is the
sensor model's perceived pose (its estimator's bias, jitter, frame hold, dropout, tracking loss and registrations), the palm
pose its delayed palm reading, and the keypoint links' poses the forward kinematics of the measured hand joints
(delayed, with the reading noise) on that palm (core/sensing/hand_kinematics.py) - the same readings the actor's
``proprioception`` and ``object_pose_in_palm`` read in the same observation. The snapshot therefore depends only on the
measured hand joints, the measured object pose in the palm frame and the object's registration. The critic's true copy
reads the same three quantities as simulated: the keypoint links are the forward kinematics of the articulation's joint
positions on its palm link, the simulator's link poses to float32 rounding (check_fr3_hand_geometry.py).

On the FR3-mounted hand the palm reading is the arm chain's palm link (fr3_link8 and the mount's fixed transform) at the
proprioception's delayed tick, the reading the FR3 actor's palm pose in the base frame is computed from. Frames: the
snapshot's keypoints are in the perceived object's frame and its rotation is palm <- object - the frame of the object's
surface tokens; only the palm-object relation enters, so the world or the FR3 base frame of the readings cancels (the
other FR3 actor inputs stay in the base frame).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.utils.configclass import configclass

from manipulation.robots import SHARPA_JOINT_NAMES, SHARPA_PALM_BODY_NAME
from manipulation.tasks.functional_grasping.core.control.joint_index import select_joints
from manipulation.tasks.functional_grasping.core.scene.object_catalog import object_catalog
from manipulation.tasks.functional_grasping.core.sensing.hand_kinematics import HandLinkKinematics, kinematics_contract
from manipulation.tasks.functional_grasping.core.sensing.sensor_model import get_sensor_model
from manipulation.tasks.functional_grasping.shape.keypoints import USD_KEYPOINTS_PATH, load_hand_keypoints
from manipulation.tasks.functional_grasping.shape.policy_table import file_sha256

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

wp.init()

HAND_OBJECT_GEOMETRY_KEY = "hand_object_geometry"
# The critic's copy of the snapshot from the simulated state (the same term with measured=False).
HAND_OBJECT_GEOMETRY_TRUE_KEY = "hand_object_geometry_true"
# The snapshot group each model's attention readout reads (core/rl/model/model.py).
HAND_OBJECT_SNAPSHOT_GROUPS = {"actor": HAND_OBJECT_GEOMETRY_KEY, "critic": HAND_OBJECT_GEOMETRY_TRUE_KEY}
# The critic's copy of the measured hand joint angles the geometry's forward kinematics reads (HandJointReading).
HAND_JOINT_READING_KEY = "hand_joint_reading"
HAND_OBJECT_TOKENS_VERSION = "hand_object_tokens/v1"
HAND_OBJECT_TOKENS_NORMALIZATION = "exact_token_snapshot_float32_bit_patterns_no_scaling"
TOKEN_TABLE_ATTRIBUTE = "_point_token_table"
# A registered object's metric cloud must equal the token table's unit cloud x its scale (float32 rounding).
REGISTRATION_TOLERANCE_M = 3.0e-8


def geometry_pose_reading(sensors, kinematics: HandLinkKinematics,
                          measured: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """The world poses the hand-object geometry reads, [x, y, z, qx, qy, qz, qw]: the keypoint links and the palm
    (N, links, 7, ``kinematics.links`` order) by forward kinematics of the joints on the palm, and the object's pose
    (N, 7). ``measured``: the sensor model's readings the actor's policy group reads (the measured joints and palm, the
    perceived object); otherwise the simulated state the critic's copies read (the articulation's joints and palm link,
    the object's root pose)."""
    state = sensors.robot_state(measured)
    return kinematics(state.joint_pos, state.palm_pose_w), sensors.object_pose_w(measured)


def hand_object_token_table(env: ManagerBasedEnv):
    """The point-token rows of every catalog object (registration = catalog slot), on the environment's device, built
    once per environment and shared by the observations and the actor's and the critic's readouts
    (attach_hand_object_tokens)."""
    from manipulation.tasks.functional_grasping.core.mdp.object_shape import shape_object_name
    from manipulation.tasks.functional_grasping.shape.point_tokens import POINT_TOKEN_TABLE_PATH, PointTokenTable

    table = getattr(env, TOKEN_TABLE_ATTRIBUTE, None)
    if table is not None:
        return table
    catalog = object_catalog(env)
    if catalog is None:
        raise ValueError("The hand-object tokens need a dataset-object scene (a TargetSet object catalog).")
    path = getattr(env.cfg, "point_token_table_path", str(POINT_TOKEN_TABLE_PATH))
    # Every configured catalog object's rows (the same table on every rank; a rank-local catalog's objects read theirs
    # by their configured slots).
    specs = catalog.configured_specs
    table = PointTokenTable(path, [shape_object_name(spec.usd_path) for spec in specs],
                            [spec.scale for spec in specs], device=env.device)
    slots = torch.tensor(catalog.global_slots, dtype=torch.long, device=table.points.device)
    metric = table.points[slots] * table.scales[slots, None, None]
    error = (metric - catalog.surface_points_m.to(metric)).abs().amax()
    if not bool(error < REGISTRATION_TOLERANCE_M):
        raise ValueError(f"The token table's unit clouds x scale differ from the catalog's metric clouds by "
                         f"{float(error):.3g} m: another cloud, order or scale.")
    setattr(env, TOKEN_TABLE_ATTRIBUTE, table)
    return table


class HandObjectGeometryObservation(ManagerTermBase):
    """The hand keypoints' token snapshot (shape/point_tokens.py), every step: one Warp launch of the links' forward
    kinematics, one of the snapshot. ``measured`` (the actor's group) or the simulated state (the critic's copy,
    observations.true_policy_group)."""

    NORMALIZATION = HAND_OBJECT_TOKENS_NORMALIZATION

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        from manipulation.tasks.functional_grasping.shape.point_tokens import SNAPSHOT_WIDTH, snapshot_columns

        super().__init__(cfg, env)
        path = getattr(env.cfg, "hand_keypoints_path", str(USD_KEYPOINTS_PATH))
        names, links, offsets = load_hand_keypoints(path)
        self.keypoint_names = tuple(names)
        self.keypoints_sha256 = file_sha256(path)
        self.COLUMNS = snapshot_columns(names)
        self._device = torch.device(env.device)
        catalog = object_catalog(env)
        if catalog is None:
            raise ValueError("The hand-object geometry needs a dataset-object scene (a TargetSet object catalog).")
        self._sensors = get_sensor_model(env)
        # The keypoint links and the palm, by forward kinematics of the joints on the palm (measured or simulated).
        bodies = sorted(set(links) | {SHARPA_PALM_BODY_NAME})
        self.kinematics = HandLinkKinematics(env.scene["robot"], bodies, env.num_envs, self._device)
        body_of = {link: index for index, link in enumerate(bodies)}
        self._palm_body = int(body_of[SHARPA_PALM_BODY_NAME])
        self._keypoint_body = wp.array(np.asarray([body_of[link] for link in links], dtype=np.int32), dtype=wp.int32,
                                       device=str(self._device))
        self._keypoint_offset = wp.array(np.asarray(offsets, dtype=np.float32), dtype=wp.vec3, device=str(self._device))
        self.tokens = hand_object_token_table(env)
        # The token table's row of each environment's object: its configured slot (the catalog's live int32 mirror).
        self._registration = catalog.global_env_object_index_int32
        if self._registration.device != self._device:
            raise ValueError("The hand-object tokens and the object catalog must be on one device.")
        self._out = torch.zeros(env.num_envs, SNAPSHOT_WIDTH, device=self._device)
        print(f"[HAND-OBJECT TOKENS] {len(self.tokens.names)} catalog objects' point-token rows, {len(names)} "
              f"keypoints, snapshot {SNAPSHOT_WIDTH} columns.")

    def __call__(self, env: ManagerBasedEnv, measured: bool = True) -> torch.Tensor:
        links, obj = geometry_pose_reading(self._sensors, self.kinematics, measured)
        self.launch_tokens(links, obj)
        return self._out

    def launch_tokens(self, body_pose: torch.Tensor, object_pose: torch.Tensor) -> None:
        """The snapshot launch of a step: every (environment, keypoint, level) into the persistent snapshot, from the
        link poses ``body_pose`` (N, links, 7, the kinematics' links) and the object pose (N, 7)."""
        from manipulation.tasks.functional_grasping.shape.point_tokens import launch_snapshot

        launch_snapshot(body_pose, object_pose, self._registration, self._keypoint_body, self._keypoint_offset,
                        self._palm_body, self.tokens, self._out)


class HandJointReadingObservation(ManagerTermBase):
    """(N, 22) the measured hand joint angles [rad] as the hand-object geometry's forward kinematics reads them (the
    sensor model's delayed reading with its noise, SHARPA_JOINT_NAMES order), unclamped: the critic's copy of that
    input (core/rl/runner_cfg.configure_measured_critic). The actor's proprioception encodes the same reading clamped to
    the joint range, so a reading beyond a limit (the noise at a joint resting at it, or the simulator's own limit
    violation) reaches the critic only here; the critic then reads every sensing-dependent input of the actor's tokens
    (this, the measured object pose in the palm frame of the policy group, the object's frozen shape). One gather."""

    COLUMNS = tuple(f"{name}_reading_rad" for name in SHARPA_JOINT_NAMES)
    NORMALIZATION = "raw_rad_unclamped_the_forward_kinematics_input"
    feature_dim = len(SHARPA_JOINT_NAMES)

    def __init__(self, cfg: ObsTerm, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._sensors = get_sensor_model(env)
        ids, found = env.scene["robot"].find_joints(list(SHARPA_JOINT_NAMES), preserve_order=True)
        if tuple(found) != SHARPA_JOINT_NAMES:
            raise RuntimeError(f"Sharpa hand joint order mismatch: {tuple(found)}.")
        self._hand_joint_ids = list(ids)

    def __call__(self, env: ManagerBasedEnv) -> torch.Tensor:
        return select_joints(self._sensors.robot_state(measured=True).joint_pos, self, "_hand_joint_ids")


@configclass
class HandJointReadingObservationCfg(ObsGroup):
    reading = ObsTerm(func=HandJointReadingObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class HandObjectGeometryObservationCfg(ObsGroup):
    geometry = ObsTerm(func=HandObjectGeometryObservation)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = True


def hand_object_geometry_contract(env: ManagerBasedEnv) -> dict | None:
    """Checkpoint record of the hand-object geometry (None when the environment has no such group): the keypoints, the
    token levels and features, the point / normal table by digest, the snapshot layout, the readout
    (core/rl/model/hand_object_attention.py) and, with the critic's true copy, its group and poses."""
    from manipulation.tasks.functional_grasping.core.rl.model.hand_object_attention import HAND_OBJECT_ATTENTION_CONFIG
    from manipulation.tasks.functional_grasping.shape import point_tokens as tokens

    observations = getattr(env.cfg, "observations", None)
    if getattr(observations, HAND_OBJECT_GEOMETRY_KEY, None) is None:
        return None
    path = getattr(env.cfg, "hand_keypoints_path", str(USD_KEYPOINTS_PATH))
    names, links, _ = load_hand_keypoints(path)
    table = hand_object_token_table(env)
    critic = None
    if getattr(observations, HAND_OBJECT_GEOMETRY_TRUE_KEY, None) is not None:
        critic = {"group": HAND_OBJECT_GEOMETRY_TRUE_KEY,
                  "poses": ("simulated_keypoint_links_by_forward_kinematics_of_the_articulation_joint_positions_on_the_"
                            "simulated_palm_link_object_its_simulated_root_pose_current_tick_no_sensor_model_state"),
                  "kernels": "the_actors_forward_kinematics_snapshot_kernel_and_token_table",
                  "readout": dict(HAND_OBJECT_ATTENTION_CONFIG),
                  "weights": "the_critics_own_module_in_the_critic_optimizer_group_fixed_critic_learning_rate",
                  "equal_to_actor_snapshot": "bit_for_bit_with_every_sensing_error_at_zero"}
    return {"group": HAND_OBJECT_GEOMETRY_KEY, "version": HAND_OBJECT_TOKENS_VERSION,
            "keypoints": list(names), "keypoints_sha256": file_sha256(path),
            "keypoint_frame": "usd_link_frames_shape_keypoints_py", "frame": SHARPA_PALM_BODY_NAME,
            "width": int(HAND_OBJECT_ATTENTION_CONFIG["output"]), "snapshot_width": tokens.SNAPSHOT_WIDTH,
            "snapshot": "216_packed_point_id_pairs_0x3f800000_or_id1_shl11_or_id0_54_object_frame_keypoints_"
                        "4_palm_from_object_xyzw_1_registration_0x3f800000_or_slot",
            "levels": [{"prefix": prefix, "neighbours": tokens.NEIGHBOURS} for prefix in tokens.LEVEL_PREFIXES],
            "points": "original_fps_ordered_unit_cloud_x_registered_scale_float32",
            "normal": "frozen_nearest_unit_visual_triangle_winding_normal_shared_across_scales",
            "search": "exact_8_nearest_per_prefix_box_pruned_tree_leaf8_ties_smaller_original_id",
            "token_features": ["r_x", "r_y", "r_z", "normal_x", "normal_y", "normal_z", "r_norm",
                               "tangent_plane_signed_distance_code"],
            "token_scaling_m": {"r": tokens.RELATIVE_SCALE_M, "r_norm": tokens.RELATIVE_SCALE_M},
            "table_schema": tokens.POINT_TOKEN_TABLE_SCHEMA, "table_sha256": table.sha256,
            "points_sha256": table.points_sha256, "normals_sha256": table.normals_sha256,
            "objects": list(table.names),
            "poses": ("measured_keypoint_links_by_forward_kinematics_of_the_delayed_noisy_hand_joint_readings_on_the_"
                      "delayed_palm_reading_object_the_sensor_models_perceived_pose"),
            "kinematics": kinematics_contract(sorted(set(links) | {SHARPA_PALM_BODY_NAME})),
            "quaternions": "xyzw",
            "normalization": HAND_OBJECT_TOKENS_NORMALIZATION, "readout": dict(HAND_OBJECT_ATTENTION_CONFIG),
            "replay": "tokens_rebuilt_from_the_stored_snapshot_by_the_same_kernel_in_rollout_and_update",
            "roles": ["actor"] + (["critic"] if critic is not None else []), "critic": critic}


__all__ = [
    "HAND_JOINT_READING_KEY",
    "HandJointReadingObservation",
    "HandJointReadingObservationCfg",
    "HAND_OBJECT_GEOMETRY_KEY",
    "HAND_OBJECT_GEOMETRY_TRUE_KEY",
    "HAND_OBJECT_SNAPSHOT_GROUPS",
    "HAND_OBJECT_TOKENS_VERSION",
    "HandObjectGeometryObservation",
    "HandObjectGeometryObservationCfg",
    "geometry_pose_reading",
    "hand_object_geometry_contract",
    "hand_object_token_table",
]
