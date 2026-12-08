from __future__ import annotations

from typing import ClassVar

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass
from isaaclab_physx.sim.schemas import PhysxRigidBodyPropertiesCfg

from manipulation.robots import (
    BRACKET_BODY_NAME,
    FR3_SHARPA_CFG,
    FLOATING_SHARPA_CFG,
    FLOATING_SHARPA_RUBBER_USD_PATH,
    SHARPA_FINGERTIP_CONTACT_BODY_NAMES,
    SHARPA_HARD_HAND_BODY_NAMES,
    SHARPA_PALM_BODY_NAME,
)
from manipulation.tasks.functional_grasping.core.scene.assets import (
    DEX_CUBE_USD,
    GROUND_PLANE_USD,
    OAK_MATERIAL_MDL,
)

"""Standalone tabletop scene for the official floating Sharpa hand."""


GRASP_HAND_QPOS: tuple[float, ...] = (
    1.204,
    -0.31415,
    0.547,
    -0.31415,
    1.220,
    0.870,
    -0.071,
    1.020,
    1.020,
    0.760,
    -0.019,
    1.020,
    1.020,
    0.750,
    0.062,
    1.020,
    1.020,
    0.001,
    0.870,
    0.058,
    1.020,
    1.020,
)


STAGE2_GRASP_HAND_QPOS: tuple[float, ...] = (
    0.848786532879,
    -0.213098675013,
    0.476986825466,
    -0.201496824622,
    0.997758507729,
    0.655545000,
    -0.053498500,
    0.768570000,
    0.768570000,
    0.631560000,
    -0.015789000,
    0.847620000,
    0.847620000,
    0.570000000,
    0.047120000,
    0.775200000,
    0.775200000,
    0.000700000,
    0.609000000,
    0.040600001812,
    0.713999986649,
    0.713999986649,
)


OBJECT_INITIAL_POSITION_M: tuple[float, float, float] = (0.0, 0.0, 0.031)


GRASP_PALM_POSITION_OBJECT_M: tuple[float, float, float] = (
    -0.091365262866,
    0.039147708565,
    0.063765481114,
)


GRASP_PALM_QUATERNION_OBJECT_XYZW: tuple[float, float, float, float] = (
    -0.237378165126,
    0.666071832180,
    -0.237378165126,
    0.666071832180,
)


INITIAL_HAND_ROOT_POSITION_M: tuple[float, float, float] = (0.0, 0.0, 0.231)


INITIAL_HAND_ROOT_QUATERNION_XYZW: tuple[float, float, float, float] = (
    0.0,
    0.7071068,
    0.0,
    0.7071068,
)


FINGERTIP_CONTACT_SENSOR_NAMES: tuple[str, ...] = (
    "thumb_object_contact",
    "index_object_contact",
    "middle_object_contact",
    "ring_object_contact",
    "pinky_object_contact",
)


HARD_HAND_OBJECT_CONTACT_SENSOR_NAMES: tuple[str, ...] = (
    "palm_object_contact",
    "thumb_mc_object_contact",
    "thumb_pp_object_contact",
    "thumb_distal_object_contact",
    "index_mcp_vl_object_contact",
    "index_pp_object_contact",
    "index_mp_object_contact",
    "index_distal_object_contact",
    "middle_mcp_vl_object_contact",
    "middle_pp_object_contact",
    "middle_mp_object_contact",
    "middle_distal_object_contact",
    "ring_mcp_vl_object_contact",
    "ring_pp_object_contact",
    "ring_mp_object_contact",
    "ring_distal_object_contact",
    "pinky_mc_object_contact",
    "pinky_mcp_vl_object_contact",
    "pinky_pp_object_contact",
    "pinky_mp_object_contact",
    "pinky_distal_object_contact",
)


HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES: tuple[str, ...] = (
    HARD_HAND_OBJECT_CONTACT_SENSOR_NAMES + FINGERTIP_CONTACT_SENSOR_NAMES
)


def _fingertip_contact_sensor(body_name: str) -> ContactSensorCfg:
    """Track force-only fingertip contact against Object then Table."""

    return ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{body_name}",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object", "{ENV_REGEX_NS}/Table"],
        # The task state uses the filtered normal-force magnitude for grasp
        # contacts and table-safety costs. Detailed point/friction/pose tracking
        # remains off because neither signal needs a full contact wrench.
        track_pose=False,
        track_contact_points=False,
        track_friction_forces=False,
        max_contact_data_count_per_prim=1,
    )


def _hand_body_contact_sensor(body_name: str) -> ContactSensorCfg:
    """Track force-only hand-body contact against Object then Table."""

    return ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{body_name}",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object", "{ENV_REGEX_NS}/Table"],
        track_contact_points=False,
        max_contact_data_count_per_prim=1,
    )


def object_table_contact_sensor() -> ContactSensorCfg:
    """Measure Object normal force on the already instrumented Table body."""
    return ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        track_pose=False,
        track_contact_points=False,
        track_friction_forces=False,
        max_contact_data_count_per_prim=1,
    )


@configclass
class LockedBodyPropertiesCfg(PhysxRigidBodyPropertiesCfg):
    """PhysxRigidBodyAPI with its locked-axis bit masks (``physxRigidBody:lockedPosAxis`` / ``lockedRotAxis``,
    x | y | z = 1 | 2 | 4), which Isaac Lab's rigid-body properties do not expose."""

    _usd_applied_schema: ClassVar[str | None] = "PhysxRigidBodyAPI"
    _usd_namespace: ClassVar[str | None] = "physxRigidBody"

    locked_pos_axis: int | None = None
    locked_rot_axis: int | None = None


def _oak_cuboid(
    size: tuple[float, float, float],
    *,
    locked: bool = False,
) -> sim_utils.CuboidCfg:
    """An oak box: a static collider, or with ``locked`` the scene's Table body - a dynamic rigid body with all three
    translation and rotation axes locked, no gravity and no sleeping, with the contact report API for the hand / arm
    sensors' Table filter and the Table/Object sensor.

    The Table is not kinematic (11-24, logs/analysis/fr3_run_20261121/objtab_1124): PhysX GPU solves a dynamic body's
    contacts with kinematic or static bodies right, but REPORTS every such contact's impulse about ceil(M / 16) times
    when the dynamic body has M > 16 shape pairs with kinematic / static bodies in all (speculative pairs within the
    contact offset included; counted over all those bodies, e.g. two kinematic table halves under one object) - the
    force matrix, the net force and the raw contact data, filtered or not; a resting convex-decomposed object read 2 or
    3 m g. Pairs of two dynamic bodies report right for every M, and with every axis locked the Table stays as immovable
    as a kinematic body (the same slip onset and lift-off; resting objects no less still; the solve path differs, so
    closed-loop trajectories are not bit-identical). Sleep threshold 0: the Table's islands never sleep, so their contact
    reports never go stale."""
    return sim_utils.CuboidCfg(
        size=size,
        rigid_props=(
            LockedBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=True,
                locked_pos_axis=7,
                locked_rot_axis=7,
                sleep_threshold=0.0,
                # The fewest solver iterations (the Table never moves): PhysX solves a scene with the largest count of
                # its bodies, and the API's default 16 / 1 had doubled every TGS substep from the object's and the
                # robot's 8 / 1 (and so changed the physics against the kinematic Table's).
                solver_position_iteration_count=1,
                solver_velocity_iteration_count=0,
            )
            if locked
            else None
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        activate_contact_sensors=locked,
        # Keep one scene-global table material instead of cloning one material
        # per component into every environment.  At 8192 environments, the
        # latter would exhaust PhysX's 64K material limit.
        physics_material_path="/World/PhysicsMaterials/OakTable",
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=0.5,
            dynamic_friction=0.5,
            restitution=0.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=str(OAK_MATERIAL_MDL),
            project_uvw=True,
            albedo_brightness=1.15,
        ),
    )


@configclass
class TabletopSceneCfg(InteractiveSceneCfg):
    """Floating hand, DexCube, workbench, contacts, and lighting."""

    # Grasp opts in; Contact must still be able to establish a grasp on the table.
    table_object_contact: ContactSensorCfg | None = None

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(usd_path=str(GROUND_PLANE_USD)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.78)),
    )

    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=_oak_cuboid(size=(1.2, 0.9, 0.05), locked=True),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, -0.025),
            rot=(0.0, 0.0, 0.7071068, 0.7071068),
        ),
    )
    table_rear_left_leg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TableRearLeftLeg",
        spawn=_oak_cuboid(size=(0.07, 0.07, 0.73)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.38, 0.53, -0.415)),
    )
    table_rear_right_leg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TableRearRightLeg",
        spawn=_oak_cuboid(size=(0.07, 0.07, 0.73)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.38, -0.53, -0.415)),
    )
    table_front_left_leg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TableFrontLeftLeg",
        spawn=_oak_cuboid(size=(0.07, 0.07, 0.73)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.38, 0.53, -0.415)),
    )
    table_front_right_leg = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/TableFrontRightLeg",
        spawn=_oak_cuboid(size=(0.07, 0.07, 0.73)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.38, -0.53, -0.415)),
    )

    robot: ArticulationCfg = FLOATING_SHARPA_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=FLOATING_SHARPA_CFG.spawn.replace(
            usd_path=str(FLOATING_SHARPA_RUBBER_USD_PATH),
            activate_contact_sensors=True,
        ),
        # Reset open and centered above the cube. The saved closed grasp remains
        # reference data only and is not used to initialize the environment.
        init_state=FLOATING_SHARPA_CFG.init_state.replace(
            pos=INITIAL_HAND_ROOT_POSITION_M,
            # Quaternion is xyzw: +90 deg about Y maps palm-local +X to world -Z.
            rot=INITIAL_HAND_ROOT_QUATERNION_XYZW,
        ),
    )

    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(DEX_CUBE_USD),
            scale=(1, 1, 1),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=1,
                max_angular_velocity=1000.0,
                max_linear_velocity=1000.0,
                max_depenetration_velocity=5.0,
                disable_gravity=False,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=OBJECT_INITIAL_POSITION_M,
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )

    thumb_object_contact = _fingertip_contact_sensor(
        SHARPA_FINGERTIP_CONTACT_BODY_NAMES[0]
    )
    index_object_contact = _fingertip_contact_sensor(
        SHARPA_FINGERTIP_CONTACT_BODY_NAMES[1]
    )
    middle_object_contact = _fingertip_contact_sensor(
        SHARPA_FINGERTIP_CONTACT_BODY_NAMES[2]
    )
    ring_object_contact = _fingertip_contact_sensor(
        SHARPA_FINGERTIP_CONTACT_BODY_NAMES[3]
    )
    pinky_object_contact = _fingertip_contact_sensor(
        SHARPA_FINGERTIP_CONTACT_BODY_NAMES[4]
    )

    palm_object_contact = _hand_body_contact_sensor(SHARPA_HARD_HAND_BODY_NAMES[0])
    thumb_mc_object_contact = _hand_body_contact_sensor(SHARPA_HARD_HAND_BODY_NAMES[1])
    thumb_pp_object_contact = _hand_body_contact_sensor(SHARPA_HARD_HAND_BODY_NAMES[2])
    thumb_distal_object_contact = _hand_body_contact_sensor(
        SHARPA_HARD_HAND_BODY_NAMES[3]
    )
    index_mcp_vl_object_contact = _hand_body_contact_sensor(
        SHARPA_HARD_HAND_BODY_NAMES[4]
    )
    index_pp_object_contact = _hand_body_contact_sensor(SHARPA_HARD_HAND_BODY_NAMES[5])
    index_mp_object_contact = _hand_body_contact_sensor(SHARPA_HARD_HAND_BODY_NAMES[6])
    index_distal_object_contact = _hand_body_contact_sensor(
        SHARPA_HARD_HAND_BODY_NAMES[7]
    )
    middle_mcp_vl_object_contact = _hand_body_contact_sensor(
        SHARPA_HARD_HAND_BODY_NAMES[8]
    )
    middle_pp_object_contact = _hand_body_contact_sensor(SHARPA_HARD_HAND_BODY_NAMES[9])
    middle_mp_object_contact = _hand_body_contact_sensor(
        SHARPA_HARD_HAND_BODY_NAMES[10]
    )
    middle_distal_object_contact = _hand_body_contact_sensor(
        SHARPA_HARD_HAND_BODY_NAMES[11]
    )
    ring_mcp_vl_object_contact = _hand_body_contact_sensor(
        SHARPA_HARD_HAND_BODY_NAMES[12]
    )
    ring_pp_object_contact = _hand_body_contact_sensor(SHARPA_HARD_HAND_BODY_NAMES[13])
    ring_mp_object_contact = _hand_body_contact_sensor(SHARPA_HARD_HAND_BODY_NAMES[14])
    ring_distal_object_contact = _hand_body_contact_sensor(
        SHARPA_HARD_HAND_BODY_NAMES[15]
    )
    pinky_mc_object_contact = _hand_body_contact_sensor(SHARPA_HARD_HAND_BODY_NAMES[16])
    pinky_mcp_vl_object_contact = _hand_body_contact_sensor(
        SHARPA_HARD_HAND_BODY_NAMES[17]
    )
    pinky_pp_object_contact = _hand_body_contact_sensor(SHARPA_HARD_HAND_BODY_NAMES[18])
    pinky_mp_object_contact = _hand_body_contact_sensor(SHARPA_HARD_HAND_BODY_NAMES[19])
    pinky_distal_object_contact = _hand_body_contact_sensor(
        SHARPA_HARD_HAND_BODY_NAMES[20]
    )

    palm_table_contact = ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{SHARPA_PALM_BODY_NAME}",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Table"],
    )

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(
            intensity=3000.0,
            color=(0.75, 0.75, 0.75),
        ),
    )


# The arm-mounted cell (AdjustOnTable, 11-19): ONE static box table (SimToolReal / Play2Perfect style) instead of the top
# and four legs, its top at the table-surface height z = 0 of the environment frame (the object's nominal start is the
# environment origin), and the FR3 base 0.50 m behind the origin on a visual pedestal (0.40 m until 11-25). The object
# leaving the box's footprint is the out-of-bounds ending (stages/adjustontable/terminations.py).
ARM_TABLE_X_BOUNDS_M: tuple[float, float] = (-0.25, 0.30)
ARM_TABLE_Y_BOUNDS_M: tuple[float, float] = (-0.35, 0.35)
ARM_TABLE_THICKNESS_M = 0.30
ARM_PEDESTAL_X_BOUNDS_M: tuple[float, float] = (-0.68, -0.37)
ARM_PEDESTAL_HALF_WIDTH_M = 0.15
# The arm and bracket bodies that can reach the table (and the object): their table contacts join the hand bodies' in
# the table safety (same thresholds); their object contacts are allowed and only logged.
ARM_CONTACT_BODY_NAMES: tuple[str, ...] = ("fr3_link4", "fr3_link5", "fr3_link6", "fr3_link7", BRACKET_BODY_NAME)
ARM_CONTACT_SENSOR_NAMES: tuple[str, ...] = tuple(f"{name}_contact" for name in ARM_CONTACT_BODY_NAMES)


def _arm_body_contact_sensor(body_name: str) -> ContactSensorCfg:
    """Force-only arm/bracket contact against Object then Table (the hand sensors' filter order)."""
    return ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{body_name}",
        update_period=0.0,
        history_length=0,
        debug_vis=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Object", "{ENV_REGEX_NS}/Table"],
        track_pose=False,
        track_contact_points=False,
        track_friction_forces=False,
        max_contact_data_count_per_prim=0,
    )


def _box_center(bounds_x: tuple[float, float], bounds_y: tuple[float, float], top: float, thickness: float):
    return (0.5 * (bounds_x[0] + bounds_x[1]), 0.5 * (bounds_y[0] + bounds_y[1]), top - 0.5 * thickness)


@configclass
class ArmTabletopSceneCfg(TabletopSceneCfg):
    """The FR3-mounted Sharpa hand at the box table: the same object, hand sensors and lighting; the floor at the box's
    bottom; one extra force-only sensor per arm/bracket body that can reach the table."""

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(usd_path=str(GROUND_PLANE_USD)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -ARM_TABLE_THICKNESS_M)),
    )
    # The box table's physics is _oak_cuboid's (the locked Table body, the scene-global OakTable physics material:
    # friction 0.5, restitution 0); its look is plain (user 11-22, "资产还简单点" - "我觉得可以"): no oak MDL, the default display
    # color like the pedestal below (and, like it, no UsdPreviewSurface material). Visual only.
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=_oak_cuboid(
            size=(ARM_TABLE_X_BOUNDS_M[1] - ARM_TABLE_X_BOUNDS_M[0], ARM_TABLE_Y_BOUNDS_M[1] - ARM_TABLE_Y_BOUNDS_M[0],
                  ARM_TABLE_THICKNESS_M),
            locked=True,
        ).replace(visual_material=None),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=_box_center(ARM_TABLE_X_BOUNDS_M, ARM_TABLE_Y_BOUNDS_M, 0.0, ARM_TABLE_THICKNESS_M),
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
    )
    table_rear_left_leg = None
    table_rear_right_leg = None
    table_front_left_leg = None
    table_front_right_leg = None
    # Visual only (no collider): the arm works above the table, and a static collider under the fixed base would only
    # add contact pairs.
    pedestal = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Pedestal",
        spawn=sim_utils.CuboidCfg(
            size=(ARM_PEDESTAL_X_BOUNDS_M[1] - ARM_PEDESTAL_X_BOUNDS_M[0], 2.0 * ARM_PEDESTAL_HALF_WIDTH_M,
                  ARM_TABLE_THICKNESS_M),
            collision_props=None,
            # No material: a UsdPreviewSurface material queries USD's shader registry (Sdr) at the spawn, and that
            # first query hung one or two of four ranks in three of four 8192-environment launches (11-20, a TBB worker
            # spinning in CreateShaderPrimFromSdrCommand). The pedestal renders in the default display color.
            visual_material=None,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=_box_center(ARM_PEDESTAL_X_BOUNDS_M, (-ARM_PEDESTAL_HALF_WIDTH_M, ARM_PEDESTAL_HALF_WIDTH_M), 0.0,
                            ARM_TABLE_THICKNESS_M),
        ),
    )
    robot: ArticulationCfg = FR3_SHARPA_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=FR3_SHARPA_CFG.spawn.replace(activate_contact_sensors=True),
    )
    fr3_link4_contact = _arm_body_contact_sensor(ARM_CONTACT_BODY_NAMES[0])
    fr3_link5_contact = _arm_body_contact_sensor(ARM_CONTACT_BODY_NAMES[1])
    fr3_link6_contact = _arm_body_contact_sensor(ARM_CONTACT_BODY_NAMES[2])
    fr3_link7_contact = _arm_body_contact_sensor(ARM_CONTACT_BODY_NAMES[3])
    sharpa_bracket_contact = _arm_body_contact_sensor(ARM_CONTACT_BODY_NAMES[4])


__all__ = ['ARM_CONTACT_BODY_NAMES', 'ARM_CONTACT_SENSOR_NAMES', 'ARM_TABLE_THICKNESS_M', 'ARM_TABLE_X_BOUNDS_M',
           'ARM_TABLE_Y_BOUNDS_M', 'ArmTabletopSceneCfg', 'FINGERTIP_CONTACT_SENSOR_NAMES', 'GRASP_HAND_QPOS', 'GRASP_PALM_POSITION_OBJECT_M', 'GRASP_PALM_QUATERNION_OBJECT_XYZW', 'HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES', 'HARD_HAND_OBJECT_CONTACT_SENSOR_NAMES', 'INITIAL_HAND_ROOT_POSITION_M', 'INITIAL_HAND_ROOT_QUATERNION_XYZW', 'OBJECT_INITIAL_POSITION_M', 'STAGE2_GRASP_HAND_QPOS', 'TabletopSceneCfg']

