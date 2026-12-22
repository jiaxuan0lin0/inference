from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils.configclass import configclass

from manipulation.robots import (
    BRACKET_BODY_NAME,
    FR3_SHARPA_CFG,
    FLOATING_SHARPA_CFG,
    FLOATING_SHARPA_RUBBER_USD_PATH,
)
from manipulation.tasks.functional_grasping.core.scene.assets import (
    DEX_CUBE_USD,
    GROUND_PLANE_USD,
    OAK_MATERIAL_MDL,
)

"""The tabletop scenes on Newton.

The table is a static collider (no rigid body): Newton's static shapes cost no solver rows and never move. The scene
holds no contact sensor: the hand / arm / object contacts are read from Newton's contact rows (core/sensing); the
``*_CONTACT_SENSOR_NAMES`` tuples below are the row names those readers keep (the PhysX line's sensor layout).
"""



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
    "thumb_cmc_vl_object_contact",
    "thumb_mc_object_contact",
    "thumb_mcp_vl_object_contact",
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



def _oak_cuboid(size: tuple[float, float, float]) -> sim_utils.CuboidCfg:
    """An oak box: a static collider (no rigid body). Its material's friction is the shape's own value; the contact
    friction of a hand / object / table pair is the pair table's (written per contact, not per shape)."""
    return sim_utils.CuboidCfg(
        size=size,
        collision_props=[sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True)],
        physics_material=sim_utils.RigidBodyMaterialBaseCfg(static_friction=0.5, dynamic_friction=0.5,
                                                            restitution=0.0),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=str(OAK_MATERIAL_MDL),
            project_uvw=True,
            albedo_brightness=1.15,
        ),
    )


@configclass
class TabletopSceneCfg(InteractiveSceneCfg):
    """Floating hand, DexCube, workbench and lighting (the floating-hand stages; not ported to Newton: the floating
    hand's USD is the PhysX asset)."""

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(usd_path=str(GROUND_PLANE_USD)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.78)),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=_oak_cuboid(size=(1.2, 0.9, 0.05)),
        init_state=AssetBaseCfg.InitialStateCfg(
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
        spawn=FLOATING_SHARPA_CFG.spawn.replace(usd_path=str(FLOATING_SHARPA_RUBBER_USD_PATH)),
        # Reset open and centered above the cube. The saved closed grasp remains
        # reference data only and is not used to initialize the environment.
        init_state=FLOATING_SHARPA_CFG.init_state.replace(
            pos=INITIAL_HAND_ROOT_POSITION_M,
            # Quaternion is xyzw: +90 deg about Y maps palm-local +X to world -Z.
            rot=INITIAL_HAND_ROOT_QUATERNION_XYZW,
        ),
    )

    # The single-object scene's DexCube; a dataset-object scene replaces the spawn with its objects' variants
    # (env_cfg.configure_dataset_objects). Newton reads the USD's rigid body and mass properties.
    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.UsdFileCfg(usd_path=str(DEX_CUBE_USD), scale=(1, 1, 1)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=OBJECT_INITIAL_POSITION_M,
            rot=(0.0, 0.0, 0.0, 1.0),
        ),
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


def _box_center(bounds_x: tuple[float, float], bounds_y: tuple[float, float], top: float, thickness: float):
    return (0.5 * (bounds_x[0] + bounds_x[1]), 0.5 * (bounds_y[0] + bounds_y[1]), top - 0.5 * thickness)


@configclass
class ArmTabletopSceneCfg(TabletopSceneCfg):
    """The FR3-mounted Sharpa hand at the box table: the same object and lighting; the floor at the box's bottom."""

    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(usd_path=str(GROUND_PLANE_USD)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -ARM_TABLE_THICKNESS_M)),
    )
    # The box table: a static collider (friction 0.5, restitution 0); its look is plain (user 11-22, "资产还简单点" -
    # "我觉得可以"): no oak MDL, the default display color like the pedestal below.
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=_oak_cuboid(
            size=(ARM_TABLE_X_BOUNDS_M[1] - ARM_TABLE_X_BOUNDS_M[0], ARM_TABLE_Y_BOUNDS_M[1] - ARM_TABLE_Y_BOUNDS_M[0],
                  ARM_TABLE_THICKNESS_M),
        ).replace(visual_material=None),
        init_state=AssetBaseCfg.InitialStateCfg(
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
            visual_material=None,
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=_box_center(ARM_PEDESTAL_X_BOUNDS_M, (-ARM_PEDESTAL_HALF_WIDTH_M, ARM_PEDESTAL_HALF_WIDTH_M), 0.0,
                            ARM_TABLE_THICKNESS_M),
        ),
    )
    robot: ArticulationCfg = FR3_SHARPA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


__all__ = ['ARM_CONTACT_BODY_NAMES', 'ARM_CONTACT_SENSOR_NAMES', 'ARM_TABLE_THICKNESS_M', 'ARM_TABLE_X_BOUNDS_M',
           'ARM_TABLE_Y_BOUNDS_M', 'ArmTabletopSceneCfg', 'FINGERTIP_CONTACT_SENSOR_NAMES', 'GRASP_HAND_QPOS',
           'GRASP_PALM_POSITION_OBJECT_M', 'GRASP_PALM_QUATERNION_OBJECT_XYZW', 'HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES',
           'HARD_HAND_OBJECT_CONTACT_SENSOR_NAMES', 'INITIAL_HAND_ROOT_POSITION_M', 'INITIAL_HAND_ROOT_QUATERNION_XYZW',
           'OBJECT_INITIAL_POSITION_M', 'STAGE2_GRASP_HAND_QPOS', 'TabletopSceneCfg']
