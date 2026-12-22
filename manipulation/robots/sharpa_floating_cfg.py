"""Task-independent configuration for the official floating-base Sharpa hand."""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from .sharpa_common import PROJECT_ROOT, SHARPA_HOME_JOINT_POS, SHARPA_JOINT_NAMES


# Keep the downloaded official asset immutable and layer project-specific
# collider/material opinions in separate ASCII USD files.
FLOATING_SHARPA_USD_PATH = (
    PROJECT_ROOT
    / "assets"
    / "sharpa_wave"
    / "wave_01"
    / "sharpa_wave_float_base_urdf_usd"
    / "right_sharpa_wave_with_float_base"
    / "right_sharpa_wave_with_float_base_MITmode.usda"
)
FLOATING_SHARPA_CONTACT_USD_PATH = (
    PROJECT_ROOT / "assets" / "sharpa_floating" / "sharpa_floating_contact.usda"
)
FLOATING_SHARPA_RUBBER_USD_PATH = (
    PROJECT_ROOT / "assets" / "sharpa_floating" / "sharpa_floating_rubber.usda"
)

# What the two hand layers author (scripts/functional_grasping/build_sharpa_hifi_colliders.py, user 12-16): Sharpa's
# high-fidelity convex hulls with Sharpa's friction classes (static = dynamic, combine average), the fingertip pads
# compliant, and a fixed 5 mm torsional patch on every hand collider (not the FR3 arm or bracket). The asset test checks
# the composed stage against it; the arm actuation contract records it.
SHARPA_HAND_CONTACT: dict = {
    "collider_source": "sharpa_hifi_mjcf_manual_decompose_v6",
    "hull_count": 56,
    # User 12-18: each distal phalanx's gray-skin shell hull split into the rigid piece under its pad (the pad's
    # friction, drawn with the pads by the friction randomization: a shell surface point the pad covers, the pad hull
    # above it along the shell's outward normal) and the gray rest (convex pieces partitioning the hull); 147 colliders.
    "distal_shell_under_pad": "rigid_piece_at_the_pad_friction_the_hull_above_the_covered_surfaces_deepest_point_along_"
                              "its_mean_normal_inside_the_prism_over_its_outline_the_rest_gray_skin_pieces",
    "collider_count": 147,
    "friction_static_equals_dynamic": {"metal": 0.1, "gray_skin": 0.6, "pad": 0.8, "distal_shell_under_pad": 0.8},
    "friction_combine": "average",
    # Per contact point (PhysX); a pad / object contact carries 1-3 points (logs/analysis/hifi_hand_20261216). Final
    # values, confirmed by the user 12-16.
    "pad_compliant_stiffness_n_m": 2500.0,
    "pad_compliant_damping_n_s_m": 50.0,
    "min_torsional_patch_radius_m": 0.005,  # user 12-16 (was 3 mm)
    "torsional_patch_radius_m": 0.0,
    "torsional_patch_on": "hand_colliders_only",
}


# The official "floating" model is a fixed-base articulation whose palm moves
# through three prismatic and three serial revolute virtual joints.
FLOATING_BASE_TRANSLATION_JOINT_NAMES: tuple[str, ...] = (
    "right_x_joint",
    "right_y_joint",
    "right_z_joint",
)
FLOATING_BASE_ROTATION_JOINT_NAMES: tuple[str, ...] = (
    "right_roll_joint",
    "right_pitch_joint",
    "right_yaw_joint",
)
FLOATING_BASE_JOINT_NAMES: tuple[str, ...] = (
    FLOATING_BASE_TRANSLATION_JOINT_NAMES + FLOATING_BASE_ROTATION_JOINT_NAMES
)
FLOATING_ALL_JOINT_NAMES: tuple[str, ...] = FLOATING_BASE_JOINT_NAMES + SHARPA_JOINT_NAMES

FLOATING_BASE_BODY_NAME = "base_root"
FLOATING_BASE_HOME_JOINT_POS: dict[str, float] = {
    name: 0.0 for name in FLOATING_BASE_JOINT_NAMES
}
FLOATING_HOME_JOINT_POS: dict[str, float] = (
    FLOATING_BASE_HOME_JOINT_POS | SHARPA_HOME_JOINT_POS
)


# Preserve the official virtual-base parameters except calibrated rotation damping. The
# source MIT USD currently authors 4 m/s on X while its URDF specifies 2 m/s on
# all translation axes; the articulation configuration uses the common 2 m/s
# value so the three Cartesian axes remain symmetric.
FLOATING_TRANSLATION_STIFFNESS = 3000.0
FLOATING_TRANSLATION_DAMPING = 100.0
FLOATING_TRANSLATION_EFFORT_LIMIT = 200.0
FLOATING_TRANSLATION_VELOCITY_LIMIT = 2.0
FLOATING_TRANSLATION_ARMATURE = 1.0

# A stiff wrist (the hand supplies the compliance; user 10-09): the official 5 N m/rad lags a 1.2 rad/s turn by
# Kd/Kp x speed ~ 16 deg. 100 N m/rad with 2.8 N m s/rad is about critically damped for the wrist's 0.012-0.019 kg m^2
# (armature included) and lags such a turn by ~0.6 deg (p95; docs/base_ik_calibration.md, 2026-10-09).
FLOATING_ROTATION_STIFFNESS = 100.0
FLOATING_ROTATION_DAMPING = 2.8
FLOATING_ROTATION_EFFORT_LIMIT = 200.0
# Euler-chain rates exceed the palm's angular speed near pitch +-pi/2; 2 rad/s clipped there at 1.2 rad/s turns.
FLOATING_ROTATION_VELOCITY_LIMIT = 4.0
FLOATING_ROTATION_ARMATURE = 0.01


FLOATING_SHARPA_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(FLOATING_SHARPA_USD_PATH),
        # Preserve the official TacMap collision-margin calibration on every
        # Sharpa collider; the six virtual-base bodies are collisionless.
        collision_props=sim_utils.CollisionPropertiesCfg(
            collision_enabled=True,
            contact_offset=2.0e-4,
            rest_offset=-1.0e-4,
            # The hand's torsional friction (user 12-15/16: a fixed 5 mm patch on every hand collider, nothing else)
            # is authored on its hulls (scripts/functional_grasping/build_sharpa_hifi_colliders.py); applying it here
            # would reach every collider of the articulation.
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=1,
        ),
        # Task scenes opt into ContactReporter APIs only when their sensors use
        # them; physical collision response remains active in either case.
        activate_contact_sensors=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos=FLOATING_HOME_JOINT_POS.copy(),
        joint_vel={".*": 0.0},
    ),
    actuators={
        "floating_translation": ImplicitActuatorCfg(
            joint_names_expr=list(FLOATING_BASE_TRANSLATION_JOINT_NAMES),
            stiffness=FLOATING_TRANSLATION_STIFFNESS,
            damping=FLOATING_TRANSLATION_DAMPING,
            joint_effort_limit=FLOATING_TRANSLATION_EFFORT_LIMIT,
            joint_velocity_limit=FLOATING_TRANSLATION_VELOCITY_LIMIT,
            armature=FLOATING_TRANSLATION_ARMATURE,
        ),
        "floating_rotation": ImplicitActuatorCfg(
            joint_names_expr=list(FLOATING_BASE_ROTATION_JOINT_NAMES),
            stiffness=FLOATING_ROTATION_STIFFNESS,
            damping=FLOATING_ROTATION_DAMPING,
            joint_effort_limit=FLOATING_ROTATION_EFFORT_LIMIT,
            joint_velocity_limit=FLOATING_ROTATION_VELOCITY_LIMIT,
            armature=FLOATING_ROTATION_ARMATURE,
        ),
        "sharpa_hand": IdealPDActuatorCfg(
            joint_names_expr=list(SHARPA_JOINT_NAMES),
            # The official MIT asset authors calibrated per-joint Kp/Kd and
            # effort/velocity limits. None deliberately resolves those values.
            stiffness=None,
            damping=None,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)


__all__ = [
    "FLOATING_ALL_JOINT_NAMES",
    "FLOATING_BASE_BODY_NAME",
    "FLOATING_BASE_HOME_JOINT_POS",
    "FLOATING_BASE_JOINT_NAMES",
    "FLOATING_BASE_ROTATION_JOINT_NAMES",
    "FLOATING_BASE_TRANSLATION_JOINT_NAMES",
    "FLOATING_HOME_JOINT_POS",
    "FLOATING_ROTATION_ARMATURE",
    "FLOATING_ROTATION_DAMPING",
    "FLOATING_ROTATION_EFFORT_LIMIT",
    "FLOATING_ROTATION_STIFFNESS",
    "FLOATING_ROTATION_VELOCITY_LIMIT",
    "FLOATING_SHARPA_CFG",
    "FLOATING_SHARPA_CONTACT_USD_PATH",
    "FLOATING_SHARPA_RUBBER_USD_PATH",
    "FLOATING_SHARPA_USD_PATH",
    "FLOATING_TRANSLATION_ARMATURE",
    "FLOATING_TRANSLATION_DAMPING",
    "FLOATING_TRANSLATION_EFFORT_LIMIT",
    "FLOATING_TRANSLATION_STIFFNESS",
    "FLOATING_TRANSLATION_VELOCITY_LIMIT",
]
