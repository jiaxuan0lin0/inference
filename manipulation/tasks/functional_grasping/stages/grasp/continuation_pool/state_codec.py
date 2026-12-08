from __future__ import annotations
import math
import torch

def as_tensor(value):
    return value if isinstance(value, torch.Tensor) else value.torch
STATE_COLUMNS = (('object_pose', (7,)), ('object_velocity', (6,)), ('robot_pose', (7,)), ('robot_velocity', (6,)), ('joint_position', (28,)), ('joint_velocity', (28,)), ('tracker._certificate_object_in_palm_position', (3,)), ('tracker._certificate_object_in_palm_quaternion', (4,)), ('tracker._final_target_hand_q', (22,)), ('tracker._final_target_palm_position_object', (3,)), ('tracker._final_target_palm_quaternion_object', (4,)), ('tracker._object_reset_position_w', (3,)), ('tracker._sampled_relative_object_height_m', ()), ('tracker._reference_lift_applied', ()), ('tracker._reference_valid', ()), ('tracker._target_object_indices', ()), ('tracker._target_hand_q', (22,)), ('tracker._target_pose_cost_pending', ()), ('tracker.certificate_candidate_ticks', ()), ('tracker.certificate_certified_errors', (3,)), ('tracker.certificate_gate_blocked_ticks', (4,)), ('tracker.certificate_hold_record', ()), ('tracker.certificate_latched', ()), ('tracker.certificate_max_drift_m', ()), ('tracker.certificate_max_drift_rad', ()), ('tracker.certificate_time_s', ()), ('tracker.certificate_window_ticks', ()), ('tracker.table_load_gate', ()), ('tracker.airborne_gate', ()), ('tracker.possession_follower', ()), ('tracker.current_contact_signature', (5,)), ('tracker.current_possession', ()), ('tracker.episode_initial_position_error_m', ()), ('tracker.episode_initial_rotation_error_rad', ()), ('tracker.episode_hand_reference_joint_rad', (22,)), ('tracker.episode_hand_reference_rms_rad', ()), ('tracker.episode_reference_position_error_m', ()), ('tracker.episode_reference_rotation_error_rad', ()), ('tracker.first_contact_latched', ()), ('tracker.initial_object_z', ()), ('tracker.object_out_of_bounds', ()), ('tracker.object_table_contact_after_prelift_time_s', ()), ('tracker.airborne_ready', ()), ('tracker.airborne_time_s', ()), ('tracker.course_possession_follower', ()), ('tracker.post_lift_time_s', ()), ('tracker.target_hand_abs_error_rad', (22,)), ('tracker.target_pose_cost_start', ()), ('lifecycle.approach_record_initialized', ()), ('lifecycle.best_contact_ready_quality', ()), ('lifecycle.best_grasp_confirmation_quality', ()), ('lifecycle.best_grasp_contact_steps', ()), ('lifecycle.best_grasp_stable_quality', ()), ('lifecycle.best_grasp_stable_steps', ()), ('lifecycle.best_hold_reward_quality', ()), ('lifecycle.best_hold_steps', ()), ('lifecycle.best_lift_quality', ()), ('lifecycle.best_other_finger_contact_quality', ()), ('lifecycle.best_pose_approach_quality', ()), ('lifecycle.best_position_approach_quality', ()), ('lifecycle.best_hand_quality', ()), ('lifecycle.best_prelift_hold_fraction', ()), ('lifecycle.best_target_quality', ()), ('lifecycle.best_thumb_contact_quality', ()), ('lifecycle.both_groups_touching', ()), ('lifecycle.contact_pose_quality', ()), ('lifecycle.contact_ready_latched', ()), ('lifecycle.contact_ready_steps_count', ()), ('lifecycle.current_lift_score', ()), ('lifecycle.drop_latched', ()), ('lifecycle.grasp_contact_steps', ()), ('lifecycle.grasp_established', ()), ('lifecycle.grasp_stable_latched', ()), ('lifecycle.grasp_stable_steps_count', ()), ('lifecycle.hold_steps', ()), ('lifecycle.lift_pose_quality', ()), ('lifecycle.lift_target_reached_latched', ()), ('lifecycle.object_contact_latched', ()), ('lifecycle.other_finger_touching', ()), ('lifecycle.phase', ()), ('lifecycle.physical_grasp_stable_latched', ()), ('lifecycle.pose_gate_latched', ()), ('lifecycle.pose_gate_release_counter', ()), ('lifecycle.pose_within_tolerance', ()), ('lifecycle.retention_loss_steps', ()), ('lifecycle.target_active_latched', ()), ('lifecycle.target_blend', ()), ('lifecycle.success_hold_steps_by_env', ()), ('lifecycle.target_pose_eligible', ()), ('lifecycle.prelift_latched', ()), ('lifecycle.prelift_steps_count', ()), ('lifecycle.target_record_initialized', ()), ('lifecycle.terminal_pose_eligible', ()), ('lifecycle.thumb_touching', ()), ('safety._table_was_contacting', ()), ('safety.excessive_object_contact_latched', ()), ('safety.object_peak_force_n', ()), ('safety.object_sustained_force_steps', ()), ('safety.severe_table_collision_latched', ()), ('safety.step_object_force_max_n', ()), ('safety.step_table_force_max_n', ()), ('safety.table_peak_force_n', ()), ('safety.table_sustained_force_steps', ()), ('manager._action', (50,)), ('manager._prev_action', (50,)), ('reward_thumb_contact_record._previous_best', ()), ('reward_finger_contact_record._previous_best', ()), ('reward_grasp_confirmation_record._previous_best', ()), ('reward_prelift_height_record._previous_best', ()), ('reward_grasp_stability_record._previous_best', ()), ('reward_prelift_hold_record._previous_best', ()), ('reward_prelift_completion._previous_best', ()), ('base._command_ready', ()), ('base_controller._command_initialized', ()), ('base_controller._command_pos_b', (3,)), ('base_controller._command_quat_b', (4,)), ('hand._command_joint_limits', (22, 2)), ('hand_controller._command_initialized', ()), ('hand_controller._feedforward_effort', (22,)), ('hand_controller._joint_pos_target', (22,)))
REBASED = ('lifecycle.cumulative_pose_approach_gain', 'lifecycle.cumulative_pose_reference_cost', 'lifecycle.cumulative_hand_cost', 'lifecycle.cumulative_hand_gain', 'lifecycle.cumulative_target_cost', 'lifecycle.cumulative_target_gain', 'reward_approach_record._previous_gain', 'reward_prelift_hand_band_cost._previous_cost', 'reward_pose_potential._previous_gain', 'reward_post_lift_table_return_cost._previous_cost', 'reward_success_hold_record._previous_best', 'reward_hand_potential._previous_gain', 'reward_table_contact_cost._previous_cost')
EXCLUDED = frozenset(('base._raw_actions', 'base_controller._delta_pose_b', 'base_controller._processed_actions', 'base_controller._raw_actions', 'hand._raw_actions', 'hand._reset_command', 'hand._reset_command_pending', 'hand._reset_feedforward', 'hand_controller._joint_vel_target', 'hand_controller._processed_actions', 'hand_controller._raw_actions', 'hand_controller._safe_joint_pos_lower', 'hand_controller._safe_joint_pos_upper', 'lifecycle._hold_hand_window_errors', 'lifecycle._hold_hand_window_valid', 'lifecycle._success_hand_window_recorded', 'lifecycle.best_success_hold_fraction', 'lifecycle.best_success_hold_steps', 'lifecycle.success_hand_window_errors', 'lifecycle.success_hand_window_valid', 'lifecycle.success_hold_steps_count', 'safety.cumulative_table_cost', 'safety.table_contact_duration_s', 'safety.table_contact_events', 'safety.table_excess_impulse_n_s', 'tracker._episode_metrics_goal_index', 'tracker._hand_reference_valid', 'tracker._initial_pose_pending', 'tracker.certificate_best_target_pose_cost', 'tracker.episode_course_lambda', 'tracker.episode_course_level', 'tracker.episode_course_level_fraction_width', 'tracker.episode_course_level_start_fraction', 'tracker.episode_hand_joint_tolerance_rad', 'tracker.episode_hand_rms_tolerance_rad', 'tracker.episode_margin_hand_enabled', 'tracker.episode_next_course_lambda', 'tracker.episode_next_hand_joint_tolerance_rad', 'tracker.episode_next_hand_rms_tolerance_rad', 'tracker.episode_next_position_tolerance_m', 'tracker.episode_next_rotation_tolerance_rad', 'tracker.episode_position_tolerance_m', 'tracker.episode_rotation_tolerance_rad', 'tracker.final_hold_steps_count', 'tracker.final_pose_eligible', 'tracker.goal_position_palm', 'tracker.goal_rotation_vector_palm', 'tracker.hand_cost', 'tracker.hand_quality', 'tracker.next_tick_bonus_blocked', 'tracker.next_tick_bonus_eligible', 'tracker.next_tick_bonus_paid', 'tracker.object_clearance_m', 'tracker.object_table_contact_force_n', 'tracker.object_table_contacting', 'tracker.object_table_excess_impulse_n_s', 'tracker.post_lift_hand_table_contact', 'tracker.post_lift_object_table_contact', 'tracker.prelift_airborne_ready', 'tracker.target_cost', 'tracker.target_hand_max_error_rad', 'tracker.target_hand_rms_error_rad', 'tracker.target_position_error_m', 'tracker.target_quality', 'tracker.target_rotation_error_rad'))
# The episode's target id is no state column: float32 holds integers exactly only up to 2^24 and target ids reach 6.3e8
# (11-17, the AdjustOnTable restore bound a rounded id). The reset assigns the target before plan_reset draws a row of
# that same target, and the pool keeps every row's target as an exact int64 (ContinuationStates.target).
EXCLUDED = EXCLUDED | frozenset(('tracker.episode_goal_index',))
# TargetSet schema 4 (11-26): the episode target's rest up axis and height, set by the reset from the drawn target - a
# restore replays a state of that same target (its identity is checked), so they are already its; never stored.
EXCLUDED = EXCLUDED | frozenset(('tracker._object_rest_up_axis_object', 'tracker._object_rest_height_m'))
EXCLUDED_GROUPS = frozenset(('base_ik',))

class ContinuationStateCodec:
    # v4 (11-17): without tracker.episode_goal_index (the pool's exact target column carries the identity).
    VERSION = 4

    def __init__(self, env):
        self.env = env
        self._restore_started = False
        self.tracker = env.action_manager.get_term('task_state')
        self.robot, self.object = (env.scene['robot'], env.scene['object'])
        groups = {'tracker': self.tracker, 'lifecycle': self.tracker.lifecycle, 'safety': self.tracker.safety, 'manager': env.action_manager}
        for name in env.reward_manager.active_terms:
            term = env.reward_manager.get_term_cfg(name).func
            if hasattr(term, '__dict__'):
                groups['reward_' + name] = term
        for name in ('base', 'hand'):
            term = env.action_manager.get_term(name)
            groups[name] = term
            groups[name + '_controller'] = term.controller
            if hasattr(term.controller, '_ik'):
                groups[name + '_ik'] = term.controller._ik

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
        self.width = start
        self.columns = {key: slice(start, end) for key, shape, start, end in self.layout}
        # The integer and boolean fields: the float32 state must hold them exactly (capture, check_exact_capture).
        self._exact_keys = [key for key, (obj, name) in self.bindings.items() if not getattr(obj, name).dtype.is_floating_point]
        self._exact_column_keys = [key for key in self._exact_keys for _ in range(self.columns[key].stop - self.columns[key].start)]
        self._exact_index = torch.tensor([column for key in self._exact_keys for column in range(self.columns[key].start, self.columns[key].stop)], dtype=torch.long, device=env.device)
        self._inexact = torch.zeros(len(self._exact_column_keys), dtype=torch.bool, device=env.device)
        self.rebased = [resolve(key) for key in REBASED]
        for key in EXCLUDED:
            resolve(key)
        seen = {id(getattr(obj, name)) for obj, name in self.bindings.values()}
        classified = set(self.bindings) | set(REBASED) | EXCLUDED
        unclassified = []
        for group, obj in groups.items():
            if group in EXCLUDED_GROUPS:
                continue
            for name, value in vars(obj).items():
                if not isinstance(value, torch.Tensor) or not value.ndim or value.shape[0] != env.num_envs or name.startswith('_fixed') or (name == '_empty_actions'):
                    continue
                key = group + '.' + name
                if key not in classified and id(value) not in seen:
                    unclassified.append(key)
        if unclassified:
            raise ValueError('Unclassified continuation tensors: ' + ', '.join(sorted(unclassified)))

    def _physical_shapes(self):
        return {'object_pose': [7], 'object_velocity': [6], 'robot_pose': [7], 'robot_velocity': [6], 'joint_position': list(as_tensor(self.robot.data.joint_pos).shape[1:]), 'joint_velocity': list(as_tensor(self.robot.data.joint_vel).shape[1:])}

    def capture(self, ids):
        origins = self.env.scene.env_origins[ids]
        physical = {'object_pose': as_tensor(self.object.data.root_pose_w)[ids].clone(), 'object_velocity': as_tensor(self.object.data.root_vel_w)[ids], 'robot_pose': as_tensor(self.robot.data.root_pose_w)[ids].clone(), 'robot_velocity': as_tensor(self.robot.data.root_vel_w)[ids], 'joint_position': as_tensor(self.robot.data.joint_pos)[ids], 'joint_velocity': as_tensor(self.robot.data.joint_vel)[ids]}
        for key in ('object_pose', 'robot_pose'):
            physical[key][:, :3] -= origins
        pieces, exact = [], []
        for key, _, _, _ in self.layout:
            if key in physical:
                value = physical[key]
            else:
                obj, name = self.bindings[key]
                value = getattr(obj, name)[ids]
                if key == 'tracker.initial_object_z':
                    value = value - origins[:, 2]
                if not value.dtype.is_floating_point:
                    exact.append(value.reshape(len(ids), -1))
            pieces.append(value.reshape(len(ids), -1).to(torch.float32))
        packed = torch.cat(pieces, -1)
        if exact:
            # float64 holds every int64 value these fields reach; a column whose float32 value differs is recorded on
            # the device and raised by check_exact_capture (no host sync on the per-step recording path).
            self._inexact |= (packed[:, self._exact_index].double() != torch.cat(exact, -1).double()).any(0)
        return packed

    def check_exact_capture(self):
        """Raise if an integer or boolean field captured since construction did not survive the float32 state; the
        pool calls it before every merge, so no such state is ever admitted or restored."""
        if bool(self._inexact.any()):
            names = sorted({self._exact_column_keys[column] for column in self._inexact.nonzero().flatten().tolist()})
            raise ValueError('Continuation state fields hold integers that float32 does not represent exactly (above '
                             '2^24): ' + ', '.join(names) + '. Keep such values out of the float state.')

    def restore(self, ids, packed):
        if packed.shape != (len(ids), self.width) or not torch.isfinite(packed).all():
            raise ValueError('Invalid Grasp simulator snapshot')
        if not self._restore_started and torch.device(self.env.device).type == 'cuda':
            with torch.cuda.device(self.env.device):
                torch.cuda.empty_cache()
        packed = packed.to(self.env.device)
        # The held feed-forward is bounded by the effort limit (actions.py): validate before writing anything.
        self.env.action_manager.get_term('hand').validate_feedforward(
            ids, packed[:, self.columns['hand_controller._feedforward_effort']],
            what='A restored continuation feed-forward torque')
        physical = {}
        for key, shape, start, end in self.layout:
            value = packed[:, start:end].reshape(len(ids), *shape)
            if key not in self.bindings:
                physical[key] = value.clone()
            else:
                obj, name = self.bindings[key]
                destination = getattr(obj, name)
                if key == 'tracker.initial_object_z':
                    value = value + self.env.scene.env_origins[ids, 2]
                destination[ids] = value.to(destination.dtype)
        for prefix, asset in (('object', self.object), ('robot', self.robot)):
            physical[prefix + '_pose'][:, :3] += self.env.scene.env_origins[ids]
            asset.write_root_pose_to_sim_index(root_pose=physical[prefix + '_pose'], env_ids=ids)
            asset.write_root_velocity_to_sim_index(root_velocity=physical[prefix + '_velocity'], env_ids=ids)
        self.robot.write_joint_position_to_sim_index(position=physical['joint_position'], env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=physical['joint_velocity'], env_ids=ids)
        base = self.env.action_manager.get_term('base')
        base.invalidate_palm_jacobian_cache()
        if hasattr(base.controller, '_ik'):
            base.controller.sync_desired_pose(ids)
        hand = self.env.action_manager.get_term('hand').controller
        hand._all_commands_initialized = False
        self.env.episode_length_buf[ids] = 0
        self.rebase_task(ids)
        self._restore_started = True

    def rebase_task(self, ids):
        tracker, progress = (self.tracker, self.tracker.lifecycle)
        for name in ('success_hold_steps_count', 'best_success_hold_steps', 'best_success_hold_fraction', 'success_hand_window_valid', '_success_hand_window_recorded', '_hold_hand_window_valid'):
            getattr(progress, name)[ids] = 0
        progress.success_hand_window_errors[ids] = 0
        progress._hold_hand_window_errors[ids] = 0
        tracker.final_hold_steps_count[ids] = 0
        tracker.final_pose_eligible[ids] = False
        for obj, name in self.rebased:
            getattr(obj, name)[ids] = 0
        if progress.potential_credit is not None:
            progress.potential_credit.reset(ids)
        for name in ('cumulative_table_cost', 'table_contact_duration_s', 'table_excess_impulse_n_s', 'table_contact_events', 'step_table_force_max_n'):
            getattr(tracker.safety, name)[ids] = 0
        tracker.object_table_excess_impulse_n_s[ids] = 0
        tracker._initial_pose_pending[ids] = False
        tracker._episode_metrics_goal_index[ids] = tracker.episode_goal_index[ids]

    def errors(self, ids):
        t = self.tracker
        return torch.stack((t.target_position_error_m[ids], t.target_rotation_error_rad[ids], t.target_hand_rms_error_rad[ids], t.target_hand_max_error_rad[ids]), -1)

    def restorable(self, ids):
        t = self.tracker
        return t._reference_valid[ids] & t.lifecycle.prelift_latched[ids] & ~t.lifecycle.drop_latched[ids] & ~t.safety.severe_table_collision_latched[ids] & ~t.safety.excessive_object_contact_latched[ids]

    def supported(self, ids):
        held = self.restorable(ids) & self.tracker.current_retaining_object[ids]
        return held & self.tracker.airborne_ready[ids]

    def progress_supported(self, ids):
        return self.restorable(ids) & self.tracker.airborne_ready[ids]

    def stored_possession(self, states):
        return states[:, self.columns['tracker.current_possession']].flatten() > 0.5

    def state_dict(self):
        return dict(version=self.VERSION, layout=self.layout, width=self.width)

    def validate_state_dict(self, state):
        if state != self.state_dict():
            raise ValueError('Replay simulator/controller snapshot layout changed')
