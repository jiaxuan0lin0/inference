"""Pose-search certification, prospective closure and frozen-command verification."""
from __future__ import annotations
from manipulation.tasks.functional_grasping.core.targets.index import TargetIndex
import math
import os
import torch
from isaaclab.utils.configclass import configclass
from manipulation.robots import SHARPA_PALM_BODY_NAME
from manipulation.tasks.functional_grasping.core.rl.smoothness_lanes import training_lanes
from manipulation.tasks.functional_grasping.core.sensing.possession import POSSESSION_FINGER_NAMES
from manipulation.tasks.functional_grasping.core.sensing.pose_metrics import pose_qualified_lift_quality
from manipulation.tasks.functional_grasping.core.mdp.potential import AbsolutePotentialCredit
from manipulation.tasks.functional_grasping.core.task_state.certificate_window import (
    CertificateWindow, CertificateWindowCfg, certificate_episode_rows, certificate_errors,
    certificate_window_fraction, charge_press_until_certified, live_grasp_in_object_frame,
    target_pose_cost, target_pose_cost_of,
)
from manipulation.tasks.functional_grasping.core.task_state.final_band import FinalBandReference
from manipulation.tasks.functional_grasping.core.task_state.tracker import TaskStateCfg, TaskStateTracker, TickSample
from .episode_noise import EpisodeNoiseScales
from .search_state import PLACE_RANGE_TOLERANCE_RAD

def validate_pose_search_task_state_cfg(cfg) -> None:
    if not cfg.object_catalog:
        raise ValueError("Pose search requires dataset objects.")
    loss_ticks = cfg.finger_loss_tolerance_ticks
    if isinstance(loss_ticks, bool) or not isinstance(loss_ticks, int) or loss_ticks < 1:
        raise ValueError("finger_loss_tolerance_ticks must be a positive number of physics ticks.")
    gate = cfg.closure_ramp_depth_m
    if gate is not None and (isinstance(gate, bool) or not isinstance(gate, (int, float)) or not math.isfinite(gate)
                             or gate <= 0.0):
        raise ValueError("closure_ramp_depth_m must be None or a positive finite length.")
    stop_limit = cfg.stop_load_limit
    stop_cost = cfg.stop_load_cost_rate
    if stop_limit is not None and (isinstance(stop_limit, bool) or not isinstance(stop_limit, (int, float))
                                   or not math.isfinite(stop_limit) or stop_limit <= 0.0):
        raise ValueError("stop_load_limit is None or a positive fraction of the effort limit.")
    if (isinstance(stop_cost, bool) or not isinstance(stop_cost, (int, float)) or not math.isfinite(stop_cost)
            or stop_cost < 0.0 or (stop_cost > 0.0 and stop_limit is None)):
        raise ValueError("stop_load_cost_rate is non-negative and needs the stop load limit.")
    opposition_cost = cfg.motor_against_stop_cost_rate
    if (isinstance(opposition_cost, bool) or not isinstance(opposition_cost, (int, float))
            or not math.isfinite(opposition_cost) or opposition_cost < 0.0
            or (opposition_cost > 0.0 and stop_limit is None)):
        raise ValueError("motor_against_stop_cost_rate is non-negative and needs the stop load limit.")
    range_tolerance = cfg.free_joint_range_tolerance_rad
    if range_tolerance is not None and (isinstance(range_tolerance, bool)
            or not isinstance(range_tolerance, (int, float)) or not math.isfinite(range_tolerance)
            or range_tolerance <= 0.0):
        raise ValueError("free_joint_range_tolerance_rad is None or a positive tolerance.")
    verify_s = cfg.verification_hold_s
    if (isinstance(verify_s, bool) or not isinstance(verify_s, (int, float)) or not math.isfinite(verify_s)
            or verify_s < 0.0):
        raise ValueError("verification_hold_s must be non-negative.")
    utility_scale = cfg.closeness_distance_scale
    if utility_scale is not None and (isinstance(utility_scale, bool) or not isinstance(utility_scale, (int, float))
            or not math.isfinite(utility_scale) or utility_scale <= 0.0):
        raise ValueError("closeness_distance_scale is None or a positive scale.")
    if cfg.certificate is None:
        raise ValueError("Pose search requires a certificate window.")
    clearance = cfg.prelift_clearance_m
    if isinstance(clearance, bool) or not math.isfinite(clearance) or clearance <= 0.0:
        raise ValueError("prelift_clearance_m must be finite and positive.")
    for name in ("window_s", "target_pose_cost_position_scale_m", "target_pose_cost_rotation_scale_rad"):
        value = getattr(cfg.certificate, name)
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"certificate.{name} must be finite and positive.")
    discount = cfg.potential_discount
    if isinstance(discount, bool) or not math.isfinite(discount) or not 0.0 < discount <= 1.0:
        raise ValueError("potential_discount must lie in (0, 1].")

class PoseSearchTaskState(TaskStateTracker):
    FEEDFORWARD_FIGHT_OUTSIDE_RANGE = True
    collect_endpoints = False
    _object_axis_load = None
    _fixed_search_stop_effort = None
    _search_range_effort = None

    def _init_stage(self, env, dtype) -> None:
        cfg = self.cfg
        validate_pose_search_task_state_cfg(cfg)
        self._object_catalog.cache_fixed_orientation()
        if cfg.free_joint_range_tolerance_rad is None or not cfg.verification_hold_s > 0.0:
            raise ValueError("The staged range rule requires its range tolerance and verification hold.")
        self.verification = None
        self._search_potential_sample_step = -1
        self._init_search(env, cfg)
        rank = (torch.distributed.get_rank() if torch.distributed.is_available() and torch.distributed.is_initialized()
                else int(os.environ.get("RANK", "0")))
        seed = env.cfg.seed
        self.episode_noise = EpisodeNoiseScales(env.num_envs, env.device, seed=0 if seed is None else int(seed), rank=rank)
        self.certificate = CertificateWindow(env.num_envs, env.device, dtype,
                                             window_s=cfg.certificate.window_s, physics_dt=env.physics_dt)
        self.search_final_window_ticks = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._search_hold_was_active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def _after_object_reset_state(self, env, dtype) -> None:
        cfg = self.cfg
        self.final_band_reference = FinalBandReference(
            env.num_envs, env.device, position_epsilon_m=cfg.final_position_tolerance_m,
            rotation_epsilon_rad=cfg.final_rotation_tolerance_rad,
            hand_rms_epsilon_rad=cfg.final_hand_rms_tolerance_rad,
            hand_joint_epsilon_rad=cfg.final_hand_joint_tolerance_rad, dtype=dtype)

    def _on_control_step_begin(self) -> None:
        if self._env.frozen_action_mask is None:
            self._env.frozen_action_mask = self.verification.active

    def _after_approach_records(self) -> None:
        self.certificate.record_start_cost(target_pose_cost(self))

    def _tick_begin(self, step: int) -> None:
        self._search_step_end = step % self._search_decimation == 0
        self._search_sample_step = step

    def _after_partner_forces(self, object_body_forces_n: torch.Tensor) -> None:
        self.search_state.sample_forces(object_body_forces_n, self._search_palm_column)

    def _after_fingers(self, finger_forces_n, finger_contacts, possession) -> None:
        self.search_state.sample_fingers(finger_forces_n, possession, running=~self._search_failed(),
                                        finger_contacts=finger_contacts)

    def _tick(self, sample: TickSample) -> None:
        lift_height_quality = self.touch_lift_height_quality(sample)
        self.lifecycle.update(**self._lifecycle_inputs(sample, lift_progress_quality=pose_qualified_lift_quality(
            lift_height_quality, sample.reference.lift_pose_quality)))
        self._update_certificate(sample.possession)
        charge_press_until_certified(self)

    def _range_rule(self, candidate, running):
        return running & self.search_state.conditions.to(torch.bool)[:, :4].all(dim=-1)

    def _finish_certificate(self, certified, all_conditions):
        in_hold = self.verification.active
        first = in_hold & ~self._search_hold_was_active
        final = torch.where(first, torch.zeros_like(self.search_final_window_ticks), self.search_final_window_ticks)
        self.search_final_window_ticks.copy_(torch.where(in_hold & all_conditions, final + 1, torch.zeros_like(final)))
        self._search_hold_was_active.copy_(in_hold)
        staged_legal = self.search_state.conditions.to(torch.bool)[:, 4]
        return torch.where(in_hold, self.search_final_window_ticks >= self.certificate.required_ticks,
                           certified & staged_legal)

    def _update_certificate(self, possession: torch.Tensor) -> None:
        self._sample_object_clearance()
        running = ~(self.lifecycle.drop_latched | self._search_failed()
                    | self.safety.severe_table_collision_latched | self.safety.excessive_object_contact_latched)
        self._update_place_closure()
        if self.cfg.stop_load_limit is not None:
            self._update_place_stop_support(running)
        if self.cfg.free_joint_range_tolerance_rad is not None:
            self._update_place_range_legality(running)
        all_conditions = self.search_state.update_conditions(
            body_pose_w=self._robot.data.body_link_pose_w.torch, object_pose_w=self._asset.data.root_link_pose_w.torch,
            up_axis_object=self.object_up_axis_object,
            rest_height_m=self.object_rest_height_m.to(self.object_clearance_m.dtype),
            possession=possession, running=running)
        candidate = self._range_rule(all_conditions, running)
        palm_position_object, palm_quaternion_object, hand_q = live_grasp_in_object_frame(self)
        errors, hand_error = certificate_errors(self, palm_position_object, palm_quaternion_object, hand_q)
        object_pose = self._asset.data.root_link_pose_w.torch
        palm_pose = self._robot.data.body_link_pose_w.torch[:, self._goal_palm_body_id]
        window = self.certificate
        certified = window.advance(candidate, object_pose_w=object_pose, palm_pose_w=palm_pose,
            target_pose_cost=target_pose_cost_of(self, palm_position_object, palm_quaternion_object, hand_q))
        certified = self._finish_certificate(certified, all_conditions)
        elapsed_s = self._env.episode_length_buf.to(window.time_s.dtype) * self._env.step_dt
        window.finish(certified, errors=errors, elapsed_s=elapsed_s, latch_each_tick=True, record_hold=True)

    @property
    def search_slots(self) -> torch.Tensor:
        return self._search_slot_of_target.slots(self.episode_goal_index)

    def goal_pose_error(self):
        return self.final_target_pose_errors()

    def _reset_after_lifecycle(self, ids) -> None:
        self.final_band_reference.reset(ids)
        self.certificate.reset(ids)
        self.search_final_window_ticks[ids] = 0
        self._search_hold_was_active[ids] = 0

    def _reset_stage(self, ids) -> None:
        self.search_state.reset(ids)
        self.search_credit.reset(ids)
        self.search_closure.reset(ids)
        self.verification.reset(ids)
        noise_ids = torch.arange(self._env.num_envs, device=self._env.device) if isinstance(ids, slice) else ids
        self.episode_noise.draw(noise_ids)

    def _stage_episode_metrics(self, ids, metrics):
        metrics["Metrics/certificate_rate"] = self.certificate.latched[ids].float().mean()
        return self._episode_metrics_goal_index[ids], self._certificate_episode_rows(ids)


    def _init_search(self, env, cfg) -> None:
        """The place search's state (mdp/contact_place_state.py): the hand's cooked collision hulls on the articulation's
        bodies, the five pad bodies and the palm, the selected targets' reference pads and palmar normals (in the reset's
        slot order) and the palm's column among the hand/object sensors."""
        import numpy as np

        from manipulation.tasks.functional_grasping.stages.pose_search.search import hand_part_index
        from manipulation.tasks.functional_grasping.stages.pose_search.search import load_hand_collision_hulls
        from manipulation.tasks.functional_grasping.stages.pose_search.search import pad_centres_local
        from manipulation.tasks.functional_grasping.stages.pose_search.search import reference_grasp_features
        from manipulation.tasks.functional_grasping.stages.pose_search.search_state import PoseSearchState
        from manipulation.tasks.functional_grasping.stages.pose_search.object_axis_load import OBJECT_SUPPORT_FLOOR

        hulls = load_hand_collision_hulls()
        names = sorted(hulls)
        body_ids, found = self._robot.find_bodies(names, preserve_order=True)
        if list(found) != names:
            raise ValueError(f"The articulation lacks hand collision bodies {sorted(set(names) - set(found))}.")
        pad_ids, _ = self._robot.find_bodies([f"right_{finger}_elastomer" for finger in POSSESSION_FINGER_NAMES],
                                             preserve_order=True)
        palm_ids, _ = self._robot.find_bodies(SHARPA_PALM_BODY_NAME, preserve_order=True)
        if len(pad_ids) != 5 or len(palm_ids) != 1:
            raise ValueError("The place search needs the five elastomer pad bodies and the palm.")
        target_ids = tuple(int(target) for target in env.cfg.events.reset_scene.params["selected_target_ids"])
        if len(target_ids) != len(cfg.grasp_targets):
            raise ValueError("The place search needs one reference grasp per selected target.")
        features = [reference_grasp_features(target.hand_q_rad, target.palm_position_object_m,
                                             target.palm_quaternion_object_xyzw) for target in cfg.grasp_targets]
        sensors = list(cfg.hand_contact_sensor_names)
        if "palm_object_contact" not in sensors:
            raise ValueError("The place search reads the palm's object force from palm_object_contact.")
        self._search_palm_column = sensors.index("palm_object_contact")
        self.search_state = PoseSearchState(
            env.num_envs, env.device, body_ids=body_ids, hulls=[hulls[name] for name in names],
            body_parts=[hand_part_index(name) for name in names], pad_body_ids=pad_ids,
            pad_local=pad_centres_local(), palm_body_id=palm_ids[0],
            reference_pads=torch.as_tensor(np.stack([pads for pads, _ in features]), dtype=torch.float32),
            reference_normals=torch.as_tensor(np.stack([normal for _, normal in features]), dtype=torch.float32),
            target_ids=target_ids, physics_dt=float(env.physics_dt), finger_loss_tolerance_ticks=cfg.finger_loss_tolerance_ticks,
            stop_support_limit=cfg.stop_load_limit,
            range_tolerance_rad=cfg.free_joint_range_tolerance_rad,
            range_support_floor=None if cfg.free_joint_range_tolerance_rad is None else OBJECT_SUPPORT_FLOOR)
        self.search_credit = AbsolutePotentialCredit(env.num_envs, env.device,
                                                            discount=cfg.potential_discount, components=1)
        self._search_slot_of_target = TargetIndex(target_ids, device=env.device)
        # The force closure (mdp/force_closure.py): every environment's certificate state, solved at each control step's
        # end (a physics tick whose count is a multiple of the decimation) and verified on every other tick; the contact
        # reader and the objects' bounding radii about their centres of mass are built on first use (they need the
        # simulation's views and mass properties).
        from manipulation.tasks.functional_grasping.stages.pose_search.force_closure import ClosureCertificate

        self.search_closure = ClosureCertificate(env.num_envs, env.device)
        self._closure_reader = None
        self._closure_rho = None
        # The prospective guidance (arm L1; mdp/prospective_closure.py), built on first use like the reader.
        self._prospective_closure = None
        self._search_decimation = int(env.cfg.decimation)
        self._search_step_end = False
        # The terminal frozen-command verification (contact_place_verify_s, mdp/place_verification.py); its action
        # freeze (FunctionalGraspingEnv.frozen_action_mask) is bound at the first control step.
        verify_s = float(cfg.verification_hold_s)
        if verify_s > 0.0:
            from manipulation.tasks.functional_grasping.stages.pose_search.verification import FrozenCommandVerification

            step_dt = float(env.step_dt)
            required = int(round(verify_s / step_dt))
            window_s = float(cfg.certificate.window_s)
            if abs(required * step_dt - verify_s) > 1.0e-6 or required * step_dt < window_s - 1.0e-9:
                raise ValueError("contact_place_verify_s must be whole control steps, at least the certificate window.")
            search = int(env.max_episode_length) - required
            if search < 1:
                raise ValueError("The place search's episode length is its search budget plus the verification hold.")
            self.verification = FrozenCommandVerification(env.num_envs, env.device, required_steps=required,
                                                        search_steps=search)

    def sample_object_axis_load(self, tick: int | None = None, check: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """The object's moments about every hand joint axis at physics tick ``tick`` (mdp/object_axis_load.py; None: the
        latest, after ``sync_latest``): the signed sum T and the absolute sum M [Nm], each (N, J) in the hand action's
        joint order, from all Object contacts (normal and friction) on the links distal to each joint; once per tick (the
        per-tick sampling passes the tick its scene tensors hold, one behind the step counter, so a later read of the same
        tick returns the same sample). Raises without the combined hand contact view or, with ``check``, on incomplete
        contact data (never read as "no load"; the flags accumulate, so a later check covers unchecked ticks)."""
        load = self._object_axis_load
        if load is None:
            contact_view = self._get_hand_contact_view()
            if contact_view is None:
                raise RuntimeError("The object axis load needs the combined hand contact view.")
            from manipulation.robots.sharpa_kinematics import SHARPA_URDF_PATH

            from manipulation.tasks.functional_grasping.core.sensing.hand_contact_view import HandContactView
            from manipulation.tasks.functional_grasping.stages.pose_search.object_axis_load import ObjectAxisLoad

            sensors = self._env.scene.sensors
            names = contact_view.sensor_names
            per_prim = max(sensors[name].cfg.max_contact_data_count_per_prim for name in names)
            friction_view = HandContactView(self._env, names, max_contact_data_count_per_prim=per_prim)
            hand = self._env.action_manager.get_term("hand")
            ids = hand._joint_ids
            ids = list(range(self._robot.num_joints))[ids] if isinstance(ids, slice) else [int(i) for i in ids]
            load = ObjectAxisLoad(contact_view, friction_view, [sensors[name].body_names[0] for name in names],
                                  list(self._robot.body_names), [self._robot.joint_names[i] for i in ids],
                                  SHARPA_URDF_PATH, self._env.num_envs, self._env.device)
            self._object_axis_load = load
        signed, magnitude = load.measure(self._get_palmar_contact_tracker().captured_poses,
                                         int(self._env._sim_step_counter) if tick is None else int(tick))
        if check:
            load.check_health()
        return signed, magnitude

    def _update_place_prospective(self, contacts: dict[str, torch.Tensor], result: dict[str, torch.Tensor],
                                  frame: torch.Tensor) -> None:
        """The control step's end's prospective guidance g_near (mdp/prospective_closure.py) into the place state, on
        the bodies' poses the step's contacts were read at: scored where the closure activation can be non-zero - the
        hand within the activation band below the rest plane at the previous tick (a 5 mm margin), every height without
        a gate - and a real accepted contact exists; elsewhere g_near = g."""
        from manipulation.tasks.functional_grasping.stages.pose_search.prospective_closure import ProspectiveClosure

        if self._prospective_closure is None:
            from manipulation.robots import SHARPA_PALM_BODY_NAME

            catalog = self._object_catalog
            self._prospective_closure = ProspectiveClosure.from_scene(
                list(self._robot.body_names), SHARPA_PALM_BODY_NAME, [spec.geometry_path for spec in catalog.specs],
                catalog.env_object_index, self._env.device)
        place = self.search_state
        gate = self.cfg.closure_ramp_depth_m
        active = (torch.ones_like(place.rest_clearance_m, dtype=torch.bool) if gate is None
                  else place.rest_clearance_m >= -(float(gate) + 0.005))
        closure = self.search_closure
        wrenches, mask = closure.primitives(contacts, self._closure_rho)
        data = self._asset.data
        prospective = self._prospective_closure.guidance(
            body_pose_w=self._get_palmar_contact_tracker().captured_poses, object_pose_w=data.root_link_pose_w.torch,
            com_b=data.body_com_pose_b.torch[:, 0, :3], contacts=contacts, real_wrenches=wrenches, real_mask=mask,
            real_lam=closure.lam, real_residuals=result["d"], real_guidance=result["guidance"], rho=self._closure_rho,
            active=active)
        place.sample_prospective(prospective)

    def _update_place_stop_support(self, running: torch.Tensor) -> None:
        """This tick's stop support of the hand joints into the place state (the stop-support rule,
        mdp/contact_place_state.ContactPlaceState.sample_stop_support): the signed DOF projected joint forces, the
        explicit actuator's applied efforts, the joint positions and the articulation's (mechanical) ranges of the hand
        joints over their effort limits."""
        from manipulation.tasks.functional_grasping.core.control.joint_index import joint_effort_limits
        from manipulation.tasks.functional_grasping.core.control.joint_index import select_joints

        hand = self._env.action_manager.get_term("hand")
        robot = hand._asset
        if self._fixed_search_stop_effort is None:
            self._fixed_search_stop_effort = select_joints(joint_effort_limits(robot, explicit_only=True), hand,
                                                          "_joint_ids")
        forces = robot.root_view.get_dof_projected_joint_forces()
        if not isinstance(forces, torch.Tensor):
            import warp as wp

            forces = wp.to_torch(forces)
        self.search_state.sample_stop_support(
            projected=select_joints(forces.reshape(self._env.num_envs, -1), hand, "_joint_ids"),
            applied=select_joints(robot.data.applied_torque.torch, hand, "_joint_ids"),
            joint_pos=select_joints(robot.data.joint_pos.torch, hand, "_joint_ids"),
            limits=select_joints(robot.data.joint_pos_limits.torch, hand, "_joint_ids"),
            effort=self._fixed_search_stop_effort, running=running)

    def _update_place_range_legality(self, running: torch.Tensor) -> None:
        """This tick's range legality of the hand joints into the place state (the range-legality rule,
        mdp/contact_place_state.ContactPlaceState.sample_range_legality): each joint's excess beyond the hand action's
        command range and the object's summed absolute moments about its axis (``sample_object_axis_load`` at the tick
        being sampled, a fresh read every tick; its health is checked once per control step by
        ``contact_place_context``) with the effort limits - the support measure of mdp/object_axis_load.py."""
        from manipulation.tasks.functional_grasping.core.control.joint_index import joint_effort_limits
        from manipulation.tasks.functional_grasping.core.control.joint_index import select_joints

        hand = self._env.action_manager.get_term("hand")
        q = select_joints(hand._asset.data.joint_pos.torch, hand, "_joint_ids")
        if self._search_range_effort is None:
            self._search_range_effort = select_joints(joint_effort_limits(hand._asset), hand, "_joint_ids").to(q.dtype)
        # The command range at these joints (with the coupled side soft limits, the side joints' coupled range at
        # their FE partners).
        limits = hand.command_joint_limits_at(q).to(q.dtype)
        excess = (q - limits[..., 1]).clamp_min(0.0) + (limits[..., 0] - q).clamp_min(0.0)
        _, support = self.sample_object_axis_load(tick=self._search_sample_step, check=False)
        self.search_state.sample_range_legality(excess=excess, support=support,
                                                 effort=self._search_range_effort.expand_as(excess), running=running)

    def _search_failed(self) -> torch.Tensor:
        """The place search's failure latches: a severe hand/table collision, a hand/object overload or the two-finger
        rule."""
        return (self.safety.severe_table_collision_latched | self.safety.excessive_object_contact_latched
                | self.search_state.contact_lost)

    def update_place_verification(self) -> None:
        """Advance the terminal frozen-command verification (mdp/place_verification.py) at this control step's end,
        once whichever reader comes first (the success and rejection terminations, the time-out, the context): the
        candidate is the place success latch - the certificate at the step's end with no failure latched."""
        verification = self.verification
        if verification is None:
            return
        self.sync_latest()
        failed = self._search_failed()
        verification.advance(int(self._env.common_step_counter), candidate=self.certificate.latched & ~failed,
                             failed=failed, episode_steps=self._env.episode_length_buf)

    def score_search_success(self, success: torch.Tensor) -> torch.Tensor:
        """kappa of the episodes succeeding at this control step's end (the success reward term calls this with the
        stage_success termination; zero elsewhere), and their endpoints recorded for the harvest: the palm and object
        poses (environment frame), the palm pose in the object frame, every joint, the held hand command and
        feed-forward torque, the base's held pose command, the joint velocities, kappa, C, the qualified fingers and their
        forces, the rest clearance, the force closure (q_FC and the axis residuals), the hand joints' largest load
        relative to their effort limits and the accepted normal force."""
        from isaaclab.utils.math import subtract_frame_transforms

        from manipulation.tasks.functional_grasping.core.control.joint_index import joint_effort_limits
        from manipulation.tasks.functional_grasping.core.control.joint_index import select_joints

        place = self.search_state
        body_pose = self._robot.data.body_link_pose_w.torch
        object_pose = self._asset.data.root_link_pose_w.torch
        slots = self.search_slots
        hand = self._env.action_manager.get_term("hand")
        # The hand joints' largest load relative to their effort limits (the hand_joint_load cost's measure) and the
        # hand's accepted normal force on the object (qualified fingers and the palm) at the success.
        joint_forces = hand._asset.root_view.get_dof_projected_joint_forces()
        if not isinstance(joint_forces, torch.Tensor):
            import warp as wp

            joint_forces = wp.to_torch(joint_forces)
        joint_forces = joint_forces.reshape(self._env.num_envs, -1).to(body_pose.dtype)
        joint_load = (select_joints(joint_forces, hand, "_joint_ids")
                      / select_joints(joint_effort_limits(hand._asset), hand, "_joint_ids")).abs().amax(dim=-1)
        normal_force = place.finger_forces_n.sum(dim=-1) + place.palm_object_force_n
        kappa = place.score_success(success, body_pose, object_pose, slots, joint_load, normal_force)
        if not self.collect_endpoints:
            return kappa
        origins = self._env.scene.env_origins
        palm = body_pose[:, place.palm_body_id]
        palm_position_object, palm_quaternion_object = subtract_frame_transforms(
            object_pose[:, :3], object_pose[:, 3:7], palm[:, :3], palm[:, 3:7])
        base = self._env.action_manager.get_term("base")
        state = {
            "object_pose_env": torch.cat((object_pose[:, :3] - origins, object_pose[:, 3:7]), dim=-1),
            "palm_pose_env": torch.cat((palm[:, :3] - origins, palm[:, 3:7]), dim=-1),
            "palm_position_object": palm_position_object, "palm_quaternion_object": palm_quaternion_object,
            "joint_pos": self._robot.data.joint_pos.torch, "joint_vel": self._robot.data.joint_vel.torch,
            "hand_command": hand.controller.joint_pos_target, "hand_feedforward": hand.feedforward_torque,
            "base_command_pos_b": base.controller.desired_ee_pos_b, "base_command_quat_b": base.controller.desired_ee_quat_b,
            "grasp_cost": place.grasp_cost, "fingers": self.current_contact_signature,
            "finger_forces_n": place.finger_forces_n, "palm_object_force_n": place.palm_object_force_n,
            "rest_clearance_m": place.rest_clearance_m,
            "episode_time_s": self._env.episode_length_buf.to(torch.float32) * self._env.step_dt,
            "pads_object": place.end_pads_object, "palm_normal_object": place.end_palm_normal_object,
            "closure_margin": place.closure_margin, "closure_residuals": place.closure_residuals,
            "joint_load": joint_load, "normal_force_n": normal_force,
        }
        if self.episode_noise is not None:
            # Provenance only: the noise scale the endpoint's episode acted with.
            state["noise_scale"] = self.episode_noise.scales
        # The smoothness lanes' (core/rl/smoothness_lanes.py) successes are not harvested.
        place.record_endpoints(success & training_lanes(self._env), slots, state)
        return kappa

    def _update_place_closure(self) -> None:
        """This physics tick's force-closure certificate (mdp/force_closure.ClosureCertificate) into the place state:
        the accepted contacts read at the body poses S2 classified them with (captured before the tick), in the object's
        frame (its centre of mass, its orientation); a solve at a control step's end, a verification otherwise."""
        if self._closure_reader is None:
            from manipulation.tasks.functional_grasping.stages.pose_search.closure_contacts import ClosureContactReader

            self._closure_reader = ClosureContactReader(self._env, self._get_hand_contact_view(),
                                                        object_filter=self.cfg.object_partner_column)
        if self._closure_rho is None:
            # Each environment's object's bounding radius about its centre of mass (its convex hull, object frame).
            catalog = self._object_catalog
            com = self._asset.data.body_com_pose_b.torch[:, 0, :3]
            rho = torch.zeros(com.shape[0], dtype=com.dtype, device=com.device)
            objects = catalog.env_object_index.to(com.device)
            for k in range(len(catalog.hull_sizes)):
                points = catalog.hull_points(k)
                envs = torch.nonzero(objects == k, as_tuple=False).flatten()
                if envs.numel():
                    hull = torch.as_tensor(points, dtype=com.dtype, device=com.device)
                    rho[envs] = torch.cdist(com[envs], hull).amax(dim=-1)
            self._closure_rho = rho
        data = self._asset.data
        frame = torch.cat((data.root_com_pose_w.torch[:, :3], data.root_link_pose_w.torch[:, 3:7]), dim=-1)
        contacts = self._closure_reader.read(self._get_palmar_contact_tracker().captured_poses, frame)
        closure = self.search_closure
        result = (closure.solve(contacts, self._closure_rho) if self._search_step_end
                  else closure.verify(contacts, self._closure_rho))
        self.search_state.sample_closure(result, closure.truncated, contacts["unknown_points"])
        if self._search_step_end:
            self._update_place_prospective(contacts, result, frame)

    def sample_search_potential(self) -> None:
        """The place search's potential at the end of a control step (its reward term calls this before it settles):
        p = G_c H + omega(h_rest) phi_FC of the step's last tick, H the height term (psi of the hand's depth below the
        rest plane; mdp/contact_place.py; its certificate solved there; omega by ``contact_place_closure_gate_m``) into
        ``contact_place_credit`` as
        p / PLACE_POTENTIAL_NORMALIZATION, zero after a failure; the terms and the height region of running episodes
        are recorded for the logs. Once per control step."""
        step = int(self._env._sim_step_counter)
        if step == self._search_potential_sample_step:
            return
        from manipulation.tasks.functional_grasping.stages.pose_search.search import POTENTIAL_LEDGER_DIVISOR
        from manipulation.tasks.functional_grasping.stages.pose_search.search import placement_potential_terms

        place = self.search_state
        guidance = self._potential_guidance(place)
        height, closure, activation = placement_potential_terms(
            place.rest_clearance_m, self.current_contact_signature, place.closure_margin, guidance,
            self.cfg.closure_ramp_depth_m)
        failed = self._search_failed()
        value = height + activation * closure
        self.search_credit.sample((value / POTENTIAL_LEDGER_DIVISOR).unsqueeze(-1), gate=~failed)
        place.sample_potential(height, closure, activation, running=~failed,
                               finger_contacts=self.current_contact_signature)
        self._search_potential_sample_step = step

    def _potential_guidance(self, place):
        return place.closure_guidance_prospective


    def search_context(self) -> torch.Tensor:
        """Fixed-scale search context: 30 measurements, followed by two verification columns in P.

        Range legality stays in the certificate; an enabled range rule checks its axis-load health here.
        """
        self.sync_latest()
        if self.cfg.free_joint_range_tolerance_rad is not None:
            load = self._object_axis_load
            if load is not None:
                load.check_health()
        window = certificate_window_fraction(self)
        verification = self.verification
        if verification is not None:
            self.update_place_verification()
        length = float(self._env.max_episode_length if verification is None else verification.search_steps)
        remaining = ((length - self._env.episode_length_buf.to(window.dtype)) / length).clamp(0.0, 1.0)
        context = self.search_state.context(
            remaining=remaining, window=window, hold_record=self.certificate.hold_record,
            baseline=self.search_credit.previous_potential[:, 0],
            object_sustained_ticks=self.safety.object_sustained_force_steps)
        parts = [context]
        if verification is not None:
            parts.append(verification.context(context.dtype))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def _certificate_episode_rows(self, ids):
        rows = certificate_episode_rows(self, ids)
        from manipulation.tasks.functional_grasping.stages.pose_search.search_state import S2_LOST
        from manipulation.tasks.functional_grasping.stages.pose_search.search_state import S2_NOT_REACHED
        place = self.search_state
        certified = self.certificate.latched[ids].to(torch.float32)
        lost = place.contact_lost[ids].to(torch.float32)
        dt = float(self._env.physics_dt)
        reached = place.first_s2_tick[ids] >= 0
        rows['search_potential_credit'] = self.search_credit.cumulative_reward[ids, 0].to(torch.float32)
        rows['contact_lost_rate'] = lost
        verification = self.verification
        if verification is not None:
            entered = verification.entered[ids]
            success, rejected = (verification.success[ids], verification.rejected[ids])
            rows['verification_entered_rate'] = entered.to(torch.float32)
            rows['verification_success_rate'] = success.to(torch.float32)
            rows['verification_failed_rate'] = rejected.to(torch.float32)
            rows['verification_ended_by_failure_rate'] = (entered & ~success & ~rejected).to(torch.float32)
            rows['verification_entry_time_s_x_entered'] = verification.entry_step[ids].clamp_min(0).to(torch.float32) * float(self._env.step_dt) * entered.to(torch.float32)
        if place.range_tolerance_rad is not None:
            rows['range_violation_ticks'] = place.range_violation_ticks[ids].to(torch.float32)
        noise = self.episode_noise
        if noise is not None:
            low = (noise.scales[ids] < 1.0).to(torch.float32)
            rows['noise_low_rate'] = low
            rows['noise_low_success_x_rate'] = low * certified
        rows['possession_not_reached_rate'] = (place.two_finger_failure_kind[ids] == S2_NOT_REACHED).to(torch.float32)
        rows['possession_lost_rate'] = (place.two_finger_failure_kind[ids] == S2_LOST).to(torch.float32)
        rows['contact_lost_time_s_x_rate'] = place.two_finger_failure_tick[ids].to(torch.float32) * dt * lost
        rows['possession_reached_rate'] = reached.to(torch.float32)
        rows['first_possession_time_s_x_reached'] = torch.where(reached, place.first_s2_tick[ids].to(torch.float32) * dt, torch.zeros_like(lost))
        rows['short_possession_losses'] = place.short_losses[ids].to(torch.float32)
        rows['longest_possession_loss_ticks'] = place.longest_loss_ticks[ids].to(torch.float32)
        rows['start_rest_clearance_m'] = place.start_rest_clearance_m[ids].to(torch.float32)
        rows['max_rest_clearance_m'] = place.max_rest_clearance_m[ids].to(torch.float32).nan_to_num(neginf=0.0)
        rows['final_rest_clearance_m'] = place.rest_clearance_m[ids].to(torch.float32)
        rows['final_contact_fingers'] = self.current_contact_signature[ids].sum(dim=-1).to(torch.float32)
        rows['final_palm_object_force_n'] = place.palm_object_force_n[ids].to(torch.float32)
        rows['near_certificate_ticks'] = place.near_ticks[ids].to(torch.float32)
        for index, name in enumerate(('possession', 'force_closure', 'rest_clearance', 'stops_unloaded', 'free_joints_in_range')):
            rows[f'near_missing_{name}_ticks'] = place.condition_failure_ticks[ids, index].to(torch.float32)
        rows['closeness_x_rate'] = place.kappa[ids].to(torch.float32) * certified
        rows['grasp_cost_x_rate'] = place.grasp_cost[ids].to(torch.float32) * certified
        from manipulation.tasks.functional_grasping.stages.pose_search.search import closure_margin_encoding
        closed = place.first_closure_tick[ids] >= 0
        rows['closure_ticks'] = place.closure_ticks[ids].to(torch.float32)
        rows['closure_reached_rate'] = closed.to(torch.float32)
        rows['first_closure_time_s_x_reached'] = torch.where(closed, place.first_closure_tick[ids].to(torch.float32) * dt, torch.zeros_like(lost))
        rows['possession_open_ticks'] = place.s2_open_ticks[ids].to(torch.float32)
        rows['max_closure_margin'] = closure_margin_encoding(place.max_closure_margin[ids])
        rows['final_closure_margin'] = closure_margin_encoding(place.closure_margin[ids])
        rows['closure_corners_left_out_max'] = place.max_closure_left_out[ids].to(torch.float32)
        rows['closure_unknown_points_max'] = place.max_closure_unknown_points[ids].to(torch.float32)
        rows['success_closure_margin_x_rate'] = closure_margin_encoding(place.success_closure_margin[ids]) * certified
        rows['success_joint_load_x_rate'] = place.success_joint_load[ids].to(torch.float32) * certified
        rows['success_normal_force_n_x_rate'] = place.success_normal_force_n[ids].to(torch.float32) * certified
        steps = place.potential_steps[ids].clamp_min(1).to(torch.float32)
        for index, name in enumerate(('potential', 'potential_height', 'potential_closure', 'closure_activation')):
            rows[f'{name}_mean'] = place.potential_sums[ids, index].to(torch.float32) / steps
        for index, name in enumerate(('below_band', 'in_band', 'above_plane')):
            rows[f'{name}_share'] = place.region_steps[ids, index].to(torch.float32) / steps
        for index, name in enumerate(('clear_fingers', 'clear_contacts')):
            rows[f'{name}_mean'] = place.clear_sums[ids, index].to(torch.float32) / steps
            rows[f'{name}_max'] = place.clear_max[ids, index].to(torch.float32)
        rows['part_potential_mean'] = place.part_potential_sum[ids].to(torch.float32) / steps
        above = place.first_above_step[ids] >= 0
        rows['above_plane_reached_rate'] = above.to(torch.float32)
        rows['first_above_plane_time_s_x_reached'] = torch.where(above, place.first_above_step[ids].to(torch.float32) * float(self._env.step_dt), torch.zeros_like(lost))
        gap_ticks = place.gap_ticks_by_fingers[ids].to(torch.float32)
        after_s2 = (place.ticks[ids] - place.first_s2_tick[ids] + 1).clamp_min(1).to(torch.float32)
        rows['possession_missing_share'] = torch.where(reached, gap_ticks.sum(dim=-1) / after_s2, torch.zeros_like(lost))
        rows['zero_finger_gap_ticks'] = gap_ticks[:, 0]
        rows['one_finger_gap_ticks'] = gap_ticks[:, 1]
        for index, name in enumerate(('short', 'medium', 'long')):
            rows[f'{name}_possession_gaps'] = place.gap_counts[ids, index].to(torch.float32)
        rows['near_limit_possession_gaps'] = place.near_limit_gaps[ids].to(torch.float32)
        rows['brief_possession_runs'] = place.brief_s2_runs[ids].to(torch.float32)
        rows['certificate_hold_record'] = self.certificate.hold_record[ids].to(torch.float32)
        return rows

@configclass
class PoseSearchTaskStateCfg(TaskStateCfg):
    class_type: type = PoseSearchTaskState
    certificate: CertificateWindowCfg = CertificateWindowCfg()
    finger_loss_tolerance_ticks: int = 240
    closure_ramp_depth_m: float | None = 0.01
    stop_load_limit: float | None = 0.1
    stop_load_cost_rate: float = 4.0
    motor_against_stop_cost_rate: float = 4.0
    free_joint_range_tolerance_rad: float | None = PLACE_RANGE_TOLERANCE_RAD
    verification_hold_s: float = 1.0
    closeness_distance_scale: float | None = 20.0
