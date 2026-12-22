from __future__ import annotations
import math
import torch
from manipulation.tensor_checks import require
from manipulation.tensor_rows import fill_rows
from manipulation.tasks.functional_grasping.core.scene import physics_draws
from manipulation.tasks.functional_grasping.core.scene.object_catalog import object_catalog
from manipulation.tasks.functional_grasping.core.sensing.sensor_model import get_sensor_model
from .state_gather import TICK, FrameGather, RowZero

def as_tensor(value):
    return value if isinstance(value, torch.Tensor) else value.torch
STATE_COLUMNS = (('object_pose', (7,)), ('object_velocity', (6,)), ('robot_pose', (7,)), ('robot_velocity', (6,)), ('joint_position', (29,)), ('joint_velocity', (29,)), ('tracker._final_target_hand_q', (22,)), ('tracker._final_target_palm_position_object', (3,)), ('tracker._final_target_palm_quaternion_object', (4,)), ('tracker._object_reset_position_w', (3,)), ('tracker._sampled_relative_object_height_m', ()), ('tracker._reference_lift_applied', ()), ('tracker._reference_valid', ()), ('tracker._target_object_indices', ()), ('tracker._target_hand_q', (22,)), ('tracker.current_contact_signature', (5,)), ('tracker.current_possession', ()), ('tracker.episode_initial_position_error_m', ()), ('tracker.episode_initial_rotation_error_rad', ()), ('tracker.first_contact_latched', ()), ('tracker.initial_object_z', ()), ('tracker.object_table_contact_after_prelift_time_s', ()), ('tracker.airborne_ready', ()), ('tracker.airborne_time_s', ()), ('tracker.post_lift_time_s', ()), ('tracker.target_hand_abs_error_rad', (22,)), ('tracker.current_finger_loads_n', (5,)), ('tracker.current_direction_score', (5,)), ('tracker.current_direction_valid', (5,)), ('tracker.current_side_realized', (5,)), ('tracker.pad_reach_best', (2,)), ('lifecycle.approach_record_initialized', ()), ('lifecycle.best_contact_ready_quality', ()), ('lifecycle.best_grasp_confirmation_quality', ()), ('lifecycle.best_grasp_contact_steps', ()), ('lifecycle.best_grasp_stable_quality', ()), ('lifecycle.best_grasp_stable_steps', ()), ('lifecycle.best_hold_reward_quality', ()), ('lifecycle.best_hold_steps', ()), ('lifecycle.best_lift_quality', ()), ('lifecycle.best_other_finger_contact_quality', ()), ('lifecycle.best_pose_approach_quality', ()), ('lifecycle.best_position_approach_quality', ()), ('lifecycle.best_hand_quality', ()), ('lifecycle.best_prelift_hold_fraction', ()), ('lifecycle.best_target_quality', ()), ('lifecycle.best_thumb_contact_quality', ()), ('lifecycle.both_groups_touching', ()), ('lifecycle.contact_pose_quality', ()), ('lifecycle.contact_ready_latched', ()), ('lifecycle.contact_ready_steps_count', ()), ('lifecycle.current_lift_score', ()), ('lifecycle.drop_latched', ()), ('lifecycle.grasp_contact_steps', ()), ('lifecycle.grasp_established', ()), ('lifecycle.grasp_stable_latched', ()), ('lifecycle.grasp_stable_steps_count', ()), ('lifecycle.hold_steps', ()), ('lifecycle.lift_pose_quality', ()), ('lifecycle.lift_target_reached_latched', ()), ('lifecycle.object_contact_latched', ()), ('lifecycle.other_finger_touching', ()), ('lifecycle.phase', ()), ('lifecycle.physical_grasp_stable_latched', ()), ('lifecycle.pose_gate_latched', ()), ('lifecycle.pose_gate_release_counter', ()), ('lifecycle.pose_within_tolerance', ()), ('lifecycle.retention_loss_steps', ()), ('lifecycle.target_active_latched', ()), ('lifecycle.target_blend', ()), ('lifecycle.success_hold_steps_by_env', ()), ('lifecycle.target_pose_eligible', ()), ('lifecycle.prelift_latched', ()), ('lifecycle.prelift_steps_count', ()), ('lifecycle.target_record_initialized', ()), ('lifecycle.terminal_pose_eligible', ()), ('lifecycle.thumb_touching', ()), ('safety._table_was_contacting', ()), ('safety.excessive_object_contact_latched', ()), ('safety.object_peak_force_n', ()), ('safety.object_sustained_force_steps', ()), ('safety.severe_table_collision_latched', ()), ('safety.step_object_force_max_n', ()), ('safety.step_table_force_max_n', ()), ('safety.table_peak_force_n', ()), ('safety.table_sustained_force_steps', ()), ('manager._action', (51,)), ('manager._prev_action', (51,)), ('reward_thumb_contact_record._previous_best', ()), ('reward_finger_contact_record._previous_best', ()), ('reward_grasp_confirmation_record._previous_best', ()), ('reward_grasp_stability_record._previous_best', ()), ('arm.held_target', (7,)), ('arm.velocity', (7,)), ('arm.ramp_start', (7,)), ('arm.ramp_end', (7,)), ('arm.ramp_velocity', (7,)), ('arm.ramp_ticks', ()), ('hand._command_joint_limits', (22, 2)), ('hand_controller._command_initialized', ()), ('hand_controller._feedforward_effort', (22,)), ('hand_controller._joint_pos_target', (22,)))
# The stored episode's lift command (lift.LiftState): its H ``step_rise`` (drawn by the native ladder start; T = the
# robot base's height - the stored robot root pose and table-height draw - + H) and link8's grasp height z_grasp
# ``grasp_height`` (bound by the reset; the rise diagnostics); a restore installs both (restore_lift_command). The
# physics draws (``physics.*``) and the sensing state (``sensors.*``) follow them
# (ContinuationStateCodec.__init__).
LIFT_COMMAND_KEY = 'lift.step_rise'
LIFT_GRASP_HEIGHT_KEY = 'lift.grasp_height'
# The configured catalog slot of the object the environment held at the capture (codec v37, the reset's object swap):
# captured, never written back - a restore checks it against the environment's current object
# (ContinuationPool._apply_restores; the reset swaps in the target's object before it restores).
OBJECT_SLOT_KEY = 'object.slot'
REBASED = ('lifecycle.cumulative_pose_approach_gain', 'lifecycle.cumulative_pose_reference_cost', 'lifecycle.cumulative_hand_cost', 'lifecycle.cumulative_hand_gain', 'lifecycle.cumulative_target_cost', 'lifecycle.cumulative_target_gain', 'reward_success_hold_record._previous_best', 'reward_table_contact_cost._previous_cost')
# The hand/object safety (object_safety.py, 11-27): the backstop's smoothed force restarts from 0 at a restore, the
# diagnostics' first-trigger flags too; the soft cost's accumulator restarts with its reward's previous value.
REBASED = REBASED + ('safety.object_force_ema_n', 'safety.old_object_trigger_seen', 'safety.table_trigger_seen',
                     'reward_hand_object_force_cost._previous_cost')
# Arm B's claw-back (rewards.FallClawback, 11-30): a restored episode counts what it earns from the restore on.
REBASED = REBASED + ('reward_fall_clawback.earned', 'tracker.fall_clawback_balance')
EXCLUDED = frozenset(('arm._raw_actions', 'hand._raw_actions', 'hand._reset_command', 'hand._reset_command_pending', 'hand._reset_feedforward', 'hand_controller._joint_vel_target', 'hand_controller._processed_actions', 'hand_controller._raw_actions', 'hand_controller._safe_joint_pos_lower', 'hand_controller._safe_joint_pos_upper', 'lifecycle.best_success_hold_fraction', 'lifecycle.best_success_hold_steps', 'lifecycle.success_hold_steps_count', 'safety.cumulative_table_cost', 'safety.table_contact_duration_s', 'safety.table_contact_events', 'safety.table_excess_impulse_n_s', 'tracker._episode_metrics_goal_index', 'tracker._initial_pose_pending', 'tracker.episode_course_lambda', 'tracker.episode_course_level', 'tracker.episode_position_tolerance_m', 'tracker.episode_rotation_tolerance_rad', 'tracker.final_hold_steps_count', 'tracker.final_pose_eligible', 'tracker.goal_position_palm', 'tracker.goal_rotation_vector_palm', 'tracker.hand_cost', 'tracker.hand_quality', 'tracker.object_clearance_m', 'tracker.object_table_contact_force_n', 'tracker.object_table_contacting', 'tracker.object_table_excess_impulse_n_s', 'tracker.post_lift_hand_table_contact', 'tracker.post_lift_object_table_contact', 'tracker.prelift_airborne_ready', 'tracker.target_cost', 'tracker.target_hand_max_error_rad', 'tracker.target_hand_rms_error_rad', 'tracker.target_position_error_m', 'tracker.target_quality', 'tracker.target_rotation_error_rad'))
# The Contact certificate (stage 0's success) and its follower / gates are gone with stage 0 (codec v15, 11-23; stored
# from v12 to v14).
EXCLUDED = EXCLUDED | frozenset(("tracker.episode_contact_required",))
# The hand/object soft cost's accumulator (object_safety.py): zeroed at a restore (rebase_task), like the table cost.
EXCLUDED = EXCLUDED | frozenset(("safety.cumulative_object_force_cost",))
# The arm monitor's summed arm / bracket object force the backstop reads (written every physics tick).
EXCLUDED = EXCLUDED | frozenset(("safety.arm_object_total",))
# The latest tick's largest hand body object force (object_safety.py; the lift's set-down edge), written every physics
# tick.
EXCLUDED = EXCLUDED | frozenset(("safety.hand_object_peak_n",))
# The active band's tensors (the contact flags here, the limits, the level, the label and the hand shaping weights
# below) follow the restored episode's start band (task_state.start_ladder, after the restore's write and forward);
# the contact memory (tracker.contact_memory) and the ladder (tracker.ladder) are never stored.
EXCLUDED = EXCLUDED | frozenset(("tracker.episode_completion_contact",))
# The episode's target id is no state column: float32 holds integers exactly only up to 2^24 and target
# ids reach 6.3e8 (11-17, the restore bound a rounded id). The reset assigns the target before plan_reset draws a row
# of that same target, and the pool keeps every row's target as an exact int64 (ContinuationStates.target).
EXCLUDED = EXCLUDED | frozenset(("tracker.episode_goal_index",))
# Until 12-02 also N8's stage >= 11 contact conditions (the direction possession, R) and T's preparation-band
# eligibility, derived each tick and never restored; removed with C0 by the user.
# The reference-contact term (K11 / N, 11-12; removed 11-23) never added a column: its ledgers lived in its own objects.
# The FR3 joint drive's plant gains are a physics draw (core/scene/pd_gains.py), not a codec column: the DR line's
# physics-draw registry (core/scene/physics_draws.py) installs the donor's draws at a restore.
# exp/way-potential-20261122: the finger-node hand term's buffers are recomputed from the restored physics every tick
# (hand_nodes.py, like the target errors); a stored state's node errors for the pool's gates are recomputed from its
# stored joints and poses (stored_node_errors). No column: the layout - and the rows of an imported checkpoint - are
# unchanged.
EXCLUDED = EXCLUDED | frozenset(("tracker.target_node_way_m", "tracker.target_node_angle_rad",
                                 "tracker.target_node_way_max_m", "tracker.target_node_angle_max_rad",
                                 "tracker.target_chain_value_m",
                                 "tracker.target_node_excess_max_m"))
# The reference approach angle and the reference hand's signed height (the same launch) and the tick's effective depth
# (the fused tick, refresh_seated at a restore) likewise.
EXCLUDED = EXCLUDED | frozenset(("tracker.target_approach_angle_rad", "tracker.target_reference_height_m",
                                 "tracker.target_effective_depth_m"))
# A native start's six staged values (published by the tracker reset; a restore never stages them).
EXCLUDED = EXCLUDED | frozenset(("tracker._start_values", "tracker._start_values_pending"))
# A0's thumb-pad pair of the latest tick (layout T, the user 11-30): the palmar walk recomputes it every tick from the
# restored physics, and the ladder's interval restarts at a restore.
EXCLUDED = EXCLUDED | frozenset(("tracker.current_pad_pair",))
# The gate nodes' own band limits (11-24, next to the palm's) follow the restored episode's start band.
EXCLUDED = EXCLUDED | frozenset(("tracker.episode_node_position_tolerance_m", "tracker.episode_node_rotation_tolerance_rad"))
# The target metrics' full validity (the ladder's geometric bands) is recomputed from the restored pose each tick.
EXCLUDED = EXCLUDED | frozenset(("tracker.target_metrics_valid", "tracker.boundary_reference_possession"))
# The fixed-final certificate's ended-episode snapshot (written at every event, read by the ending's metrics).
EXCLUDED = EXCLUDED | frozenset(("tracker.ended_fixed_final", "tracker.ended_fixed_final_alt",
                                 # The dual criterion's fixed-final hold at the other palm metric (rebased with the
                                 # configured one in rebase_task) and its eligibility (recomputed each tick).
                                 "tracker.final_hold_steps_count_alt", "tracker.final_pose_eligible_alt"))
# Plan C (PLAN_C_v2 4.1 L7, 4.3): the current row's participation flags and finger-part weights follow the restored
# episode's start row (task_state.start_ladder binds them before the restore installs its baselines); the palm's
# six-point error m6 (section 6) is recomputed from the restored pose each tick, like the wrist errors. The ladder's own
# state (h, c, g, the masks, the interval, the snapshot) lives in tracker.ladder and is never stored: a restore starts it
# from the row's donor_h.
EXCLUDED = EXCLUDED | frozenset(("tracker.episode_shape", "tracker.episode_coupled",
                                 "tracker.episode_recall", "tracker.episode_kept", "tracker.episode_palm_gate",
                                 "tracker.episode_pad_gate", "tracker.episode_contact_gate",
                                 "tracker.target_palm6_error_m"))
# C1's other row bindings and diagnostics: the recall / K length and the follower times of the current row (rebound by
# start_ladder), the wrist's distance (recomputed each tick; the palm error itself on the wrist arm). The best-so-far
# ledger (tracker.best_progress, best_progress.py) is a plain object, never stored: a restore installs its bests.
EXCLUDED = EXCLUDED | frozenset(("tracker.episode_recall_length_m", "tracker.target_wrist_position_error_m"))
# Zeroed at a restore: the coupling log's previous q (the memory is cleared too).
REBASED = REBASED + ("tracker.memory_q_previous",)
# The table backstop's force EMA (core/sensing/safety.py, exp/fr3-table-clamp-20261127): from zero at a restore.
REBASED = REBASED + ("safety.table_force_ema_n",)
# TargetSet schema 4 (11-26): the episode target's rest up axis and height, set by the reset from the drawn target - a
# restore replays a state of that same target, so they are already its; never stored.
EXCLUDED = EXCLUDED | frozenset(("tracker._object_rest_up_axis_object", "tracker._object_rest_height_m"))
# The arm's windup / limit discard (12-11): recomputed by every control step.
EXCLUDED = EXCLUDED | frozenset(("arm.discard_steps",))
EXCLUDED_GROUPS = frozenset()
# A pool frame's stored errors (ContinuationStateCodec.errors): the palm position [m] and rotation [rad] at the wrist,
# the worst pad's way [m] and angle [rad], the palm's six-point error m6 [m] (PLAN_C_v2 section 6; appendix R2 (8)).
ERROR_COLUMNS = ('palm_position', 'palm_rotation', 'pad_way', 'pad_angle', 'palm6_position')
# The palm metrics (the task state's ``palm_points``): the column of ERROR_COLUMNS that measures the palm position.
PALM_POSITION_COLUMN = {'wrist': 0, 'six': 4}
CLASSIFIED = frozenset(key for key, _ in STATE_COLUMNS) | frozenset(REBASED) | EXCLUDED


def unclassified_tensors(groups, num_envs, seen=frozenset()):
    """The per-environment tensors of ``groups`` (name -> object) that no list classifies - STATE_COLUMNS (stored),
    REBASED (zeroed at a restore) or EXCLUDED (rebound at the episode's ladder start or recomputed). The codec refuses to start with
    any: a new per-environment field must say what a restore does with it. ``seen``: ids of tensors already bound
    under another name."""
    unclassified = []
    for group, obj in groups.items():
        if group in EXCLUDED_GROUPS:
            continue
        for name, value in vars(obj).items():
            if not isinstance(value, torch.Tensor) or not value.ndim or value.shape[0] != num_envs or name.startswith('_fixed') or (name == '_empty_actions'):
                continue
            key = group + '.' + name
            if key not in CLASSIFIED and id(value) not in seen:
                unclassified.append(key)
    return sorted(unclassified)

class ContinuationStateCodec:
    # v4 (11-10): without tracker.object_out_of_bounds, a flag nothing set (the metric reads the termination now).
    # v5 (11-11, N8): + the per-finger loads, direction scores and their validity (the stage >= 11 gate of a stored state
    # with the reference table and the stored object orientation; the restored recall baseline) and the preceding
    # completed interval's H with its valid bit (the table-unloading ledger's restored baseline).
    # v6 (exp/side-lift-20261115): + the per-finger side-realized bits next to the direction data (every arm), so a stored
    # state's gates count the same witnesses as the live ones and a restore installs them (stored_possession; until
    # 12-02 also stored_preparation_contact).
    # exp/hz60-baseline-scale1000-20261117 numbered its own v5 (11-17): without tracker.episode_goal_index (the pool's
    # exact target column carries the identity).
    # v7 (the merge of both, 11-17): v6's direction / H / side-realized columns without tracker.episode_goal_index; the
    # stored-state gates take each row's exact int64 target (stored_possession).
    # v8 (11-18, feat/dr-additions-20261120): without the episode hand reference (the target's frozen open-hand
    # reference, hand_reference).
    # v8 (11-19, feat/fr3-arm-20261119): the FR3-mounted hand: 29 joints, 51 latent actions, the arm's held target and
    # executed velocity in place of the floating base's accumulated palm command (the next control step ramps from the
    # restored target).
    # v9 (11-20, feat/fr3-dr-20261120): the merge of both, with the arm command delay (core/sensing/sensor_model.py):
    # the FR3 controller's ramp state (its start, end, velocity feed-forward and ticks since the arrival) next to the
    # PC's held target and executed velocity; a restore continues the controller's ramp.
    # v9 (11-20, feat/dr-additions-20261120): + the episode's sensing state (``sensors.*``: every draw, the event state,
    # the rings in episode order; core/sensing/sensor_model.py capture_episode), its lift command H (``lift.step_rise``)
    # and its physics draws (``physics.*``: the object density, the friction factors; core/scene/physics_draws.py) - a
    # restored episode continues the stored one's sensing, command and physics, consistent with the memory restored with
    # it (user 11-20).
    # v10 (11-20, feat/fr3-dr-c3-20261120): the merge of both v9: the FR3 state columns and ramp, the episode's sensing
    # state with the arm's command FIFO (its ring in episode order, the pre-episode and the last sent joint target) and
    # the fr3_link8 pose of the proprioception ring; the physics draws with the PD gain factors (core/scene/pd_gains.py)
    # and the episode's table height dh (core/mdp/arm_reset.py; the base's height itself is the stored robot root pose).
    # v10 (11-20, feat/fr3-impedance-20261120): the FR3 in torque mode - + the controller's latest commanded torque (the
    # torque-rate limiter's state), restored with the ramp.
    # v11 (11-20): the merge of both v10: + arm.torque; the physics draws with the arm joint friction
    # (core/scene/arm_friction.py).
    # v12 (11-20, Codex final review #4): the Contact certificate's live window, latch and anchors (``certificate.*``)
    # in place of the tracker's never-updated copies: a restored episode continues its window instead of restarting it.
    # v13 (11-20, the absolute lift command): + the episode's grasp height z_grasp (``lift.grasp_height``) after its
    # rise dH (``lift.step_rise``): a restored episode keeps its H_abs = z_grasp + dH.
    # v14 (11-20, the tracking-loss model "family A", Codex design round 2): the sensor episode state's gap /
    # registration state, both bias parts and the held frame with its exposure stamp (sensor_model.EpisodeStateLayout).
    # v15 (11-23, exp/fr3-nodes-20261123): without the Contact certificate's window, latch and anchors and the stage-0
    # follower / gates (stage 0 removed with the 10-stage course).
    # v16 (11-23, the command filter of 024e0fd9, core/control/command_filter.py; there codec v15 on the v14 layout):
    # + the filter states (``arm_filter.speed``, ``hand_filter.position`` / ``.feedforward``, the previous executed
    # requests): a restore continues the donor's filter with its held commands.
    # v17 (11-24, exp/fr3-nodes-20261123): without the per-episode reference errors (the course bands read constants).
    # v18 (11-25, plan C): the same columns; the rebound row tensors of the ladder layouts (EXCLUDED) and the frames'
    # errors with the palm's six-point error m6 (ERROR_COLUMNS); no stored-state node errors (a row's band is its
    # donor_h + 1, nothing is recomputed from a stored state).
    # v19 (11-26, PLAN_D): + the episode's object start height (``lift.object_start_height``) after its grasp height:
    # a restored episode keeps its height target start + dH (C is never stored, so the C anchor never is).
    # v20 (11-27, best-so-far shaping): the same columns; the potential rewards' REBASED buffers gone, the hand/object
    # safety's EMA, flags and soft-cost accumulator classified; a restore installs the best-so-far ledger.
    # v21 (11-27): without the hold column's follower (``tracker.course_possession_follower``, dead with the potentials).
    # v22 (11-28, exp/fr3-lift-v2-20261128): without the preceding completed interval's H and its valid bit
    # (``tracker.table_unloading_h`` / ``_valid``: the table-unloading quantity is gone); the reference fingers' pad
    # maxima and the hand object peak classified (recomputed every tick).
    # v23 (11-29, the user's reference hold duration): + the reference hold's run tau (``tracker.reference_hold_run``)
    # and its episode best (``tracker.reference_hold_best``, the best-so-far ledger's B of the quantity): a restore keeps
    # the donor's run and best, the ledger installs that best (best_progress.py).
    # v24 (11-29, layout R): without the reachability memory and the wrong-side check's buffer (both removed, the
    # user 11-29); the table's normal force classified (recomputed every tick). The record reset's value ring and the
    # object reach distances are the ledger's (installed, never stored).
    # v25 (11-30, the per-exposure object pose delay): the sensing state's object frames in flight by their due tick
    # (``sensors.object_arrivals``: pose, exposure and due ticks) in place of the per-tick held-frame ring and the
    # reset's reading (``sensors.object_ring`` / ``sensors.initial``); ``sensors.held`` the delivered frame.
    # v26 (11-30, the user's reachability duration): + its run tau_D (``tracker.reach_duration_run``) and its episode
    # best (``tracker.reach_duration_best``) beside the reference hold's: a restore keeps the donor's, the ledger
    # installs the best (best_progress.py).
    # v27 (11-30, layout T's A0 pad reach): + its two records (``tracker.pad_reach_best``, -1 pending): a restore keeps
    # the donor's, the ledger installs them.
    # v28 (11-30, Codex round 5): - the switch hold's run ``tracker.reference_hold_run`` (restarts at a restore like the
    # ladder's counts; its best stays).
    # v29 (11-30, the hold-break claw-back): - the two duration bests (``tracker.reference_hold_best``,
    # ``tracker.reach_duration_best``): both durations are two-way levels on their clocks, a restore installs the
    # restored clock's level (the reachability clock stays a column).
    # v30 (11-30, the base-relative lift target; bb91ec194's v27 of exp/fr3-liftbsf-geosupport-20261130): without the
    # object's start height (``lift.object_start_height``): T = the robot base's height + H (the stored root pose and
    # table-height draw give the base).
    # v31 (12-01, exp/fr3-implicit-pd-20261201): without the controller's commanded torque (``arm.torque``, the
    # torque-rate limiter's state): the arm is PhysX's implicit joint PD on the ramp's targets, which the restored ramp
    # gives.
    # v32 (12-02, the reachability rows and guidance removed): without the reachability duration's clock
    # (``tracker.reach_duration_run``); layout T has 18 rows (a donor h of the 28-row layout means another row).
    # v33 (12-02, C0 / C / P, the direction condition and R removed): the same columns; the snapshot identity no longer
    # records R's angle, and the pool takes no frame from B10's confirmation on (a v32 pool may hold lift-row frames
    # bound before C).
    # v34 (12-07, ladder A restored): the same columns; layout T has 28 rows again (a donor h of the 18-row layout
    # means another row).
    # v35 (2026-12-18, the user's group B): without the command filter's states (``arm_filter.speed``,
    # ``hand_filter.position`` / ``.feedforward``): the filter is removed.
    # v36 (12-18, the Newton port): the same columns but the floating base's command FIFO (``sensors.base_ring`` /
    # ``base_pre`` / ``base_sent``), which only a floating-base robot carries now; captured and restored in one launch
    # each (state_gather.py).
    # v37 (12-19, the reset's object swap): + the object's configured catalog slot (``object.slot``) before the lift
    # command: captured, never restored; a restore requires it to equal the environment's current object.
    VERSION = 37

    def __init__(self, env):
        self.env = env
        self._restore_started = False
        self.tracker = env.action_manager.get_term('task_state')
        self.robot, self.object = (env.scene['robot'], env.scene['object'])
        groups = {'tracker': self.tracker, 'lifecycle': self.tracker.lifecycle, 'safety': self.tracker.safety,
                  'manager': env.action_manager}
        for name in env.reward_manager.active_terms:
            term = env.reward_manager.get_term_cfg(name).func
            if hasattr(term, '__dict__'):
                groups['reward_' + name] = term
        for name in ('arm', 'hand'):
            term = env.action_manager.get_term(name)
            groups[name] = term
            if hasattr(term, 'controller'):
                groups[name + '_controller'] = term.controller

        def resolve(key):
            group, name = key.split('.', 1)
            if group not in groups or not hasattr(groups[group], name):
                raise ValueError('Missing continuation binding: ' + key)
            obj = groups[group]
            value = getattr(obj, name)
            if not isinstance(value, torch.Tensor) or not value.ndim or value.shape[0] != env.num_envs:
                raise ValueError('Invalid per-environment continuation binding: ' + key)
            return (obj, name)
        self.bindings = {}
        self.layout = []
        start = 0
        shapes = self._physical_shapes()
        for key, shape in STATE_COLUMNS:
            if key in shapes:
                if list(shape) != list(shapes[key]):
                    raise ValueError('Physical continuation shape differs: ' + key)
            else:
                obj, name = resolve(key)
                if tuple(getattr(obj, name).shape[1:]) != shape:
                    raise ValueError('Continuation binding shape differs: ' + key)
                self.bindings[key] = (obj, name)
            end = start + math.prod(shape)
            self.layout.append((key, list(shape), start, end))
            start = end
        # After STATE_COLUMNS the environment's object slot, the episode's command H, its physics draws and its sensing
        # state: the slot, H and the draws are per-environment records packed with the bindings, the sensing state the
        # sensor model's own packed rows.
        self.sensors = get_sensor_model(env)
        self._physics_fields = physics_draws.fields(env)
        episode = [(OBJECT_SLOT_KEY, ()), (LIFT_COMMAND_KEY, ()), (LIFT_GRASP_HEIGHT_KEY, ())]
        episode += [('physics.' + key, shape) for key, shape in physics_draws.layout(env)]
        episode += [('sensors.' + key, shape) for key, shape in self.sensors.episode_layout().columns]
        self._state_columns = len(self.layout)
        for key, shape in episode:
            end = start + math.prod(shape)
            self.layout.append((key, list(shape), start, end))
            start = end
        self.width = start
        self.columns = {key: slice(start, end) for key, shape, start, end in self.layout}
        self._physics_columns = slice(self.columns[LIFT_GRASP_HEIGHT_KEY].stop,
                                      start - self.sensors.episode_layout().width)
        self._gather = self._frame_gather()
        # The integer and boolean fields: the float32 state must hold them exactly (capture, check_exact_capture): the
        # capture flags each column whose float32 value is not its integer.
        self._column_keys = [key for key, _, first, last in self.layout for _ in range(last - first)]
        self._inexact = torch.zeros(self.width, dtype=torch.int32, device=env.device)
        self.rebased = [resolve(key) for key in REBASED]
        self._rebase = RowZero(self._rebased_getters(), env.device)
        for key in EXCLUDED:
            resolve(key)
        seen = {id(getattr(obj, name)) for obj, name in self.bindings.values()}
        unclassified = unclassified_tensors(groups, env.num_envs, seen)
        if unclassified:
            raise ValueError('Unclassified continuation tensors: ' + ', '.join(unclassified))

    def _physical_shapes(self):
        return {'object_pose': [7], 'object_velocity': [6], 'robot_pose': [7], 'robot_velocity': [6], 'joint_position': list(as_tensor(self.robot.data.joint_pos).shape[1:]), 'joint_velocity': list(as_tensor(self.robot.data.joint_vel).shape[1:])}

    def _frame_gather(self):
        """The packed row's column table (state_gather.FrameGather), in the layout's order: the physical state (the
        simulator's buffers, read again at every capture; positions relative to the environment's origin; restored
        through the simulator's writes), the bindings (their current tensors; integer fields checked for exactness, the
        object's initial height relative to the origin), the lift command and the physics draws (restored by their own
        writes: restore_lift_command, physics_draws.restore) and the sensing episode state (sensor_model.
        EpisodeStateLayout: values, ticks relative to the start, the episode tick, rings in episode order; world
        positions relative to the origin)."""
        env = self.env
        sensors = self.sensors
        gather = FrameGather(torch.device(env.device), env.scene.env_origins, start=sensors.start,
                             count=lambda: sensors.count)
        xyz = {0: 0, 1: 1, 2: 2}
        data = {'object_pose': (lambda: as_tensor(self.object.data.root_pose_w), xyz),
                'object_velocity': (lambda: as_tensor(self.object.data.root_vel_w), None),
                'robot_pose': (lambda: as_tensor(self.robot.data.root_pose_w), xyz),
                'robot_velocity': (lambda: as_tensor(self.robot.data.root_vel_w), None),
                'joint_position': (lambda: as_tensor(self.robot.data.joint_pos), None),
                'joint_velocity': (lambda: as_tensor(self.robot.data.joint_vel), None)}
        for key, _, _, _ in self.layout[:self._state_columns]:
            if key in data:
                source, axes = data[key]
                gather.add(source, origin_axes=axes, restore=False)
                continue
            obj, name = self.bindings[key]
            gather.add(lambda obj=obj, name=name: getattr(obj, name),
                       origin_axes={0: 2} if key == 'tracker.initial_object_z' else None,
                       exact=not getattr(obj, name).dtype.is_floating_point)
        catalog = object_catalog(env)
        gather.add(lambda: catalog.global_env_object_index, exact=True, restore=False)
        gather.add(lambda: self.tracker.lift.step_rise, restore=False)
        gather.add(lambda: self.tracker.lift.grasp_height, restore=False)
        for value in self._physics_fields:
            gather.add(value, restore=False)
        layout = sensors.episode_layout()
        axes = dict(zip(layout.positions.tolist(), layout.axes.tolist()))
        offset = 0

        def add(tensor, ring=False, mode=0):
            nonlocal offset
            width = tensor.shape[0] * tensor.shape[2] if ring else math.prod(tensor.shape[1:])
            local = {column - offset: axis for column, axis in axes.items() if offset <= column < offset + width}
            gather.add(tensor, ring=ring, mode=mode, origin_axes=local)
            offset += width

        for _, value in layout.values:
            add(value)
        for _, value in layout.ticks:
            add(value, mode=TICK)
        gather.add_episode_tick()
        offset += 1
        for _, ring in layout.rings:
            add(ring, ring=True)
        if gather.width != self.width:
            raise ValueError('The continuation frame gather does not cover the layout.')
        return gather

    def attach_memory(self, memory_width):
        """The paired codec's columns after the physical ones: the burn-in window's start memory and its length
        (paired_memory.PairedMemoryCodec; captured, never restored here)."""
        self._gather.add_memory(memory_width)
        self._gather.add_window()

    def capture(self, ids, memory=None, into=None):
        """(len(ids), width) float32: these environments' frames (one launch, state_gather.FrameGather); with
        ``memory`` (the burn-in's frame_source) the paired codec's memory and window length columns after them. With
        ``into`` = (ring (R, rows, width), rows (k,), counter (rows,), R) each frame goes to ring[counter[row] % R,
        row] instead (nothing returned). The rows' non-finite column counts stay in ``captured_nonfinite`` until the
        next capture."""
        columns = self._gather.width if memory is not None else self.width
        self.captured_nonfinite = torch.empty(len(ids), dtype=torch.int32, device=self.env.device)
        if into is not None:
            self._gather.capture(ids, columns, into[0], self.captured_nonfinite, self._inexact, memory, into[1:])
            return None
        packed = torch.empty(len(ids), columns, dtype=torch.float32, device=self.env.device)
        self._gather.capture(ids, columns, packed, self.captured_nonfinite, self._inexact, memory)
        return packed

    def capture_failed(self):
        """Whether a captured integer or boolean field did not survive the float32 state (a device bool, no host
        read): check_exact_capture's condition."""
        return self._inexact.any()

    def check_exact_capture(self):
        """Raise if an integer or boolean field captured since construction did not survive the float32 state; the
        pool calls it before every merge, so no such state is ever admitted or restored."""
        if bool(self._inexact.any()):
            names = sorted({self._column_keys[column] for column in self._inexact.nonzero().flatten().tolist()})
            raise ValueError('Continuation state fields hold integers that float32 does not represent exactly (above '
                             '2^24): ' + ', '.join(names) + '. Keep such values out of the float state.')

    def restore(self, ids, packed):
        if packed.shape != (len(ids), self.width):
            raise ValueError('Invalid AdjustOnTable simulator snapshot')
        require(torch.isfinite(packed), ValueError, 'Invalid AdjustOnTable simulator snapshot')
        if not self._restore_started and torch.device(self.env.device).type == 'cuda':
            with torch.cuda.device(self.env.device):
                torch.cuda.empty_cache()
        packed = packed.to(self.env.device)
        # The held feed-forward is bounded by the effort limit (actions.py): validate before writing anything.
        self.env.action_manager.get_term('hand').validate_feedforward(
            ids, packed[:, self.columns['hand_controller._feedforward_effort']],
            what='A restored continuation feed-forward torque')
        physical = {key: packed[:, start:end].reshape(len(ids), *shape).clone()
                    for key, shape, start, end in self.layout[:self._state_columns] if key not in self.bindings}
        # The bindings and the stored episode's sensing state replace what the reset drew (one launch,
        # state_gather.FrameGather.restore); the physics draws and the lift command follow (physics_draws.restore,
        # restore_lift_command).
        self._gather.restore(ids, packed)
        self.sensors.episodes_restored()
        # The robot's root writes leave the invalidation (the pose and velocity caches, the forward kinematics of these
        # rows) to its joint writes that follow (Isaac Lab's skip_forward).
        for prefix, asset, skip in (('object', self.object, False), ('robot', self.robot, True)):
            physical[prefix + '_pose'][:, :3] += self.env.scene.env_origins[ids]
            asset.write_root_pose_to_sim_index(root_pose=physical[prefix + '_pose'], env_ids=ids, skip_forward=skip)
            asset.write_root_velocity_to_sim_index(root_velocity=physical[prefix + '_velocity'], env_ids=ids,
                                                   skip_forward=skip)
        self.robot.write_joint_position_to_sim_index(position=physical['joint_position'], env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=physical['joint_velocity'], env_ids=ids)
        hand = self.env.action_manager.get_term('hand').controller
        hand._all_commands_initialized = False
        physics_draws.restore(self.env, ids, packed[:, self._physics_columns])
        fill_rows(self.env.episode_length_buf, ids, 0)
        self.rebase_task(ids)
        self._restore_started = True

    def restore_lift_command(self, ids, packed):
        """The stored episode's lift command (``packed``: the restored rows) - its H and link8's grasp height z_grasp -
        in place of the native start's (task_state.start_ladder drew an H, reset.AdjustOnTableReset bound z_grasp); a
        restore's ladder start draws none and binds T from H and the restored base."""
        lift = self.tracker.lift
        lift.step_rise[ids] = packed[:, self.columns[LIFT_COMMAND_KEY]].flatten()
        lift.grasp_height[ids] = packed[:, self.columns[LIFT_GRASP_HEIGHT_KEY]].flatten()

    def _rebased_getters(self):
        """The task state a restore sets to zero (False): the success holds, the final holds and eligibilities, REBASED,
        the episode's table and object cost accumulators (the control step's force maxima step_table_force_max_n,
        step_object_force_max_n - critic inputs, observations.py - keep the stored frame's values), the pending
        initial pose capture. Getters: a task object's attribute is read at every restore."""
        tracker = self.tracker
        named = [(tracker.lifecycle, name) for name in ('success_hold_steps_count', 'best_success_hold_steps',
                                                         'best_success_hold_fraction')]
        named += [(tracker, name) for name in ('final_hold_steps_count', 'final_hold_steps_count_alt',
                                               'final_pose_eligible', 'final_pose_eligible_alt')]
        named += list(self.rebased)
        named += [(tracker.safety, name) for name in ('cumulative_table_cost', 'cumulative_object_force_cost',
                                                      'table_contact_duration_s', 'table_excess_impulse_n_s',
                                                      'table_contact_events')]
        named += [(tracker, 'object_table_excess_impulse_n_s'), (tracker, '_initial_pose_pending')]
        return [lambda obj=obj, name=name: getattr(obj, name) for obj, name in named]

    def rebase_task(self, ids):
        """The restored rows' rebased task state (_rebased_getters) zeroed in one launch; the episode metrics' target is
        the restored episode's."""
        self._rebase(ids)
        tracker = self.tracker
        tracker._episode_metrics_goal_index[ids] = tracker.episode_goal_index[ids]


    def errors(self, ids):
        """(len(ids), len(ERROR_COLUMNS)) the latest tick's ERROR_COLUMNS - the wrist palm position and rotation, the
        worst pad's way and angle, the palm's six-point error m6: a frame's score (by the arm's palm metric) and the
        episode-group logs."""
        t = self.tracker
        # Column 0 the wrist's distance on either arm (Codex round 3 item 4: on the six-point arm target_position_error_m
        # is m6).
        return torch.stack((t.target_wrist_position_error_m[ids], t.target_rotation_error_rad[ids],
                            t.target_node_way_max_m[ids], t.target_node_angle_max_rad[ids],
                            t.target_palm6_error_m[ids]), -1)

    def frame_fields(self):
        """The per-environment tensors a frame's bookkeeping reads (record_kernel.RECORD_FRAME): errors' five sources,
        restorable's five terms (valid, prelift, drop, severe table, excessive object), supported's retention, the
        confirmed h, the ended target and the episode's target - errors, restorable and supported evaluated in one
        launch."""
        t = self.tracker
        return (t.target_wrist_position_error_m, t.target_rotation_error_rad, t.target_node_way_max_m,
                t.target_node_angle_max_rad, t.target_palm6_error_m, t._reference_valid, t.lifecycle.prelift_latched,
                t.lifecycle.drop_latched, t.safety.severe_table_collision_latched,
                t.safety.excessive_object_contact_latched, t.current_retaining_object, t.ladder.h, t.ladder.ended_target,
                t.episode_goal_index)

    def restorable(self, ids):
        t = self.tracker
        return t._reference_valid[ids] & t.lifecycle.prelift_latched[ids] & ~t.lifecycle.drop_latched[ids] & ~t.safety.severe_table_collision_latched[ids] & ~t.safety.excessive_object_contact_latched[ids]

    def supported(self, ids):
        held = self.restorable(ids) & self.tracker.current_retaining_object[ids]
        return held

    def progress_supported(self, ids):
        return self.restorable(ids)

    def stored_possession(self, states, targets, level):
        """The stored state's success-gate possession (the live completion contact: reference fingers,
        task_state.reference_possession_of), from its stored per-finger signature and physical S2 and each row's exact
        target id ``targets`` (int64; the state holds none), judged at band level ``level`` ((rows,) or (rows, k)). Pool
        admission (supported) keeps physical S2 (gates v2). The witnesses are the live rule's
        (task_state.side_witness_mask): the stored loaded fingers, or where the semantics gates that level on the side
        the stored side-realized bits (v6) - no weaker stored rule. Returns ``level``'s shape."""
        signature = states[:, self.columns['tracker.current_contact_signature']] > 0.5
        side = states[:, self.columns['tracker.current_side_realized']] > 0.5
        physical = states[:, self.columns['tracker.current_possession']].flatten() > 0.5
        identity = self.tracker.reference_possession_of(signature, targets, physical)
        realized = self.tracker.reference_possession_of(side, targets, physical)
        level = torch.as_tensor(level, device=states.device)
        shape = (-1,) + (1,) * (level.ndim - 1)
        return torch.where(self.tracker.side_witness_mask(level), realized.reshape(shape), identity.reshape(shape))

    def state_dict(self):
        # The stored direction data mean something only with the reference table they were scored against: part of the
        # snapshot layout's identity (the table: the TargetSet's, a448410). The stored side-realized bits (v6) likewise
        # with the side test's offset and cone angle.
        from manipulation.tasks.functional_grasping.core.sensing.reference_direction import (
            REFERENCE_SIDE_CONE_RAD, REFERENCE_SIDE_OFFSET_M)
        from manipulation.tasks.functional_grasping.core.targets.reference_contacts import reference_table_digest

        table_digest = reference_table_digest(self.env.cfg.events.reset_scene.params["target_set_path"])
        return dict(version=self.VERSION, layout=self.layout, width=self.width,
                    reference_table_digest=table_digest, reference_side_offset_m=REFERENCE_SIDE_OFFSET_M,
                    reference_side_cone_rad=REFERENCE_SIDE_CONE_RAD)

    def validate_state_dict(self, state):
        if state != self.state_dict():
            raise ValueError('Replay simulator/controller snapshot layout changed')
