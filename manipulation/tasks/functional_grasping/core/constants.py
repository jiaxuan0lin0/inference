import math

# PPO gamma and every stage's potential-credit discount, per control step. 0.998 again since 12-16 (user: the next
# from-scratch run is rule B with gamma 0.998): an e-folding time of 1 / (60 x -ln 0.998) = 8.3 s, the published 60 Hz
# convention with lambda 0.95 and the 16-step rollout. 12-15 to 12-16 0.99 (1.66 s, SimToolReal's 60 Hz value; the
# rule B g99 run, stopped 12-16 at update 7810); 0.998 from 11-15; 0.999 at 20 Hz before.
DISCOUNT = 0.998
TARGET_LIFT_HEIGHT_M = 0.15


HAND_REFERENCE_ACTIVATION_START_M = 0.18


HAND_REFERENCE_ACTIVATION_FULL_M = 0.05


POSE_GATE_RELEASE_DISTANCE_M = 0.08


POSE_GATE_RELEASE_TIME_S = 0.20


POSE_REFERENCE_CONTACT_COST_RATE = 0.05


POSE_REFERENCE_GRASP_COST_RATE = 0.25


POSITION_APPROACH_STD_M = 0.10


HAND_REFERENCE_TOLERANCE_RAD: tuple[float, ...] = (
    0.18,
    0.10,
    0.18,
    0.10,
    0.20,
    0.20,
    0.12,
    0.22,
    0.22,
    0.20,
    0.12,
    0.22,
    0.22,
    0.20,
    0.12,
    0.22,
    0.22,
    0.10,
    0.20,
    0.12,
    0.22,
    0.22,
)


TOUCH_READY_TIME_S = 0.025


GRASP_CONFIRM_TIME_S = 0.15


GRASP_STABLE_TIME_S = 0.30


TERMINAL_POSE_QUALITY_ENTER = 0.75


TERMINAL_POSE_QUALITY_KEEP = 0.70


PRELIFT_CLEARANCE_M = 0.02


POST_LIFT_CLEARANCE_M = 0.01


OBJECT_TABLE_CONTACT_FORCE_N = 0.1


FINAL_POSITION_TOLERANCE_M = 0.010


FINAL_ROTATION_TOLERANCE_RAD = math.radians(10.0)


FINAL_HAND_RMS_TOLERANCE_RAD = 0.10


FINAL_HAND_JOINT_TOLERANCE_RAD: tuple[float, ...] = (0.20,) * 22


POSSESSION_FINGER_FORCE_N = 0.1


HAND_TABLE_ALLOWANCE_N = 5.0


TABLE_CONTACT_DURATION_COST_RATE = 0.10


TABLE_CONTACT_EXCESS_FORCE_COST_RATE = 0.05


TABLE_CONTACT_MAXIMUM_COST_RATE = 3.0


HAND_TABLE_SUSTAINED_LIMIT_N = 25.0


SUSTAINED_LIMIT_WINDOW_S = 1.0 / 48.0


HAND_TABLE_INSTANT_LIMIT_N = 45.0


# The backstop on the total hand/arm-table force's per-tick EMA (weight 0.1, SimToolReal) [N] (since the table clamp
# probe exp/fr3-table-clamp-20261127).
TABLE_FORCE_EMA_LIMIT_N = 100.0


# The table force cost (the user 12-01, with the arm's implicit joint PD; stages/adjustontable/table_force_cost.py): per
# physics tick the measured table force's excess above the cap at the most-pressing watched body (the hand and the arm /
# bracket bodies) [N], charged at the rate [1 / (N s)] of the former table clamp's excess cost (11-27: a static press of
# 30-60 N leaves an excess of 10-40 N, so 0.075 makes holding 60 N cost the old soft cost's cap
# TABLE_CONTACT_MAXIMUM_COST_RATE = 3 / s; 45 N: 1.9 / s, 30 N: 0.75 / s).
TABLE_FORCE_EXCESS_CAP_N = 20.0


TABLE_FORCE_EXCESS_COST_RATE = 0.075


__all__ = ['DATASET_TARGET_POSITION_INPUT_SCALE_M', 'DECIMATION', 'DISCOUNT', 'control_decimation', 'FINAL_HAND_JOINT_TOLERANCE_RAD', 'FINAL_HAND_RMS_TOLERANCE_RAD', 'FINAL_POSITION_TOLERANCE_M', 'FINAL_ROTATION_TOLERANCE_RAD', 'GRASP_CONFIRM_TIME_S', 'GRASP_STABLE_TIME_S', 'HAND_HEIGHT_RANGE_M', 'HAND_OBJECT_INSTANT_LIMIT_N', 'HAND_OBJECT_SUSTAINED_LIMIT_N', 'HAND_REFERENCE_ACTIVATION_FULL_M', 'HAND_REFERENCE_ACTIVATION_START_M', 'HAND_REFERENCE_TOLERANCE_RAD', 'HAND_TABLE_ALLOWANCE_N', 'HAND_TABLE_INSTANT_LIMIT_N', 'HAND_TABLE_SUSTAINED_LIMIT_N', 'HAND_TILT_LIMIT_RAD', 'HAND_XY_OFFSET_M', 'OBJECT_TABLE_CONTACT_FORCE_N', 'OBJECT_TABLE_PRESS_ALLOWANCE_N', 'OBJECT_XY_OFFSET_M', 'PHYSICS_FREQUENCY_HZ', 'POLICY_FREQUENCY_HZ', 'POSE_GATE_RELEASE_DISTANCE_M', 'POSE_GATE_RELEASE_TIME_S', 'POSE_REFERENCE_CONTACT_COST_RATE', 'POSE_REFERENCE_GRASP_COST_RATE', 'POSITION_APPROACH_STD_M', 'POSSESSION_FINGER_FORCE_N', 'POST_LIFT_CLEARANCE_M', 'PRELIFT_CLEARANCE_M', 'SUSTAINED_LIMIT_WINDOW_S', 'TABLE_FORCE_EMA_LIMIT_N', 'TABLE_FORCE_EXCESS_CAP_N', 'TABLE_FORCE_EXCESS_COST_RATE', 'TABLE_CONTACT_DURATION_COST_RATE', 'TABLE_CONTACT_EXCESS_FORCE_COST_RATE', 'TABLE_CONTACT_MAXIMUM_COST_RATE', 'TARGET_LIFT_HEIGHT_M', 'TARGET_POSE_COST_HAND_SCALE_RAD', 'TERMINAL_POSE_QUALITY_ENTER', 'TERMINAL_POSE_QUALITY_KEEP', 'TOUCH_READY_TIME_S']


PHYSICS_FREQUENCY_HZ = 240.0


# The policy / control rate (user 2026-11-15: 60 Hz, 20 Hz until then). Every physical quantity is defined in seconds,
# Hz or per second and converted with the control step; counted in control steps or PPO updates by design: the 16-step
# rollout and TBPTT, GAE lambda, the exploration std per step and every schedule in PPO updates.
POLICY_FREQUENCY_HZ = 60.0


def control_decimation(physics_frequency_hz: float, policy_frequency_hz: float) -> int:
    """Physics ticks per control step; raises unless the policy rate divides the physics rate into whole ticks."""
    if not (math.isfinite(physics_frequency_hz) and math.isfinite(policy_frequency_hz)
            and 0.0 < policy_frequency_hz <= physics_frequency_hz):
        raise ValueError(f"The policy rate {policy_frequency_hz} Hz must be positive and at most the physics rate "
                         f"{physics_frequency_hz} Hz.")
    ratio = physics_frequency_hz / policy_frequency_hz
    decimation = round(ratio)
    if abs(ratio - decimation) > 1.0e-9:
        raise ValueError(f"The physics rate {physics_frequency_hz} Hz is not a whole multiple of the policy rate "
                         f"{policy_frequency_hz} Hz (ratio {ratio}).")
    return decimation


DECIMATION = control_decimation(PHYSICS_FREQUENCY_HZ, POLICY_FREQUENCY_HZ)


OBJECT_XY_OFFSET_M = 0.05


HAND_XY_OFFSET_M = 0.05


HAND_HEIGHT_RANGE_M = (0.50, 0.70)


HAND_TILT_LIMIT_RAD = math.radians(15.0)


DATASET_TARGET_POSITION_INPUT_SCALE_M = 0.30


HAND_OBJECT_SUSTAINED_LIMIT_N = HAND_TABLE_SUSTAINED_LIMIT_N


HAND_OBJECT_INSTANT_LIMIT_N = HAND_TABLE_INSTANT_LIMIT_N








OBJECT_TABLE_PRESS_ALLOWANCE_N = 5.0

TARGET_POSE_COST_HAND_SCALE_RAD: tuple[float, ...] = (0.20,) * 22
