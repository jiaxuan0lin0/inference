"""Original tool certificate: two fingers, every-tick range legality, real closure."""
from __future__ import annotations
from manipulation.tasks.functional_grasping.core.targets.index import TargetIndex
import torch
from isaaclab.utils.configclass import configclass
from manipulation.robots import SHARPA_PALM_BODY_NAME
from manipulation.tasks.functional_grasping.core.sensing.possession import POSSESSION_FINGER_NAMES
from manipulation.tasks.functional_grasping.core.mdp.potential import AbsolutePotentialCredit
from manipulation.tasks.functional_grasping.core.task_state.certificate_window import CertificateWindow
from ..search_state import PoseSearchState
from ..task_state import PoseSearchTaskState, PoseSearchTaskStateCfg, validate_pose_search_task_state_cfg

class PoseSearchCheckState(PoseSearchState):
    def process_clock(self) -> torch.Tensor:
        return self.s2_loss_ticks

class PoseSearchCheckTaskState(PoseSearchTaskState):

    def _init_stage(self, env, dtype) -> None:
        cfg = self.cfg
        validate_pose_search_task_state_cfg(cfg)
        self.verification = None
        self.episode_noise = None
        self._search_potential_sample_step = -1
        self._init_search(env, cfg)
        self.certificate = CertificateWindow(env.num_envs, env.device, dtype,
                                             window_s=cfg.certificate.window_s, physics_dt=env.physics_dt)

    def search_context(self) -> torch.Tensor:
        """Append the tool's per-joint range columns when its range rule is enabled."""
        context = super().search_context()
        if self.cfg.free_joint_range_tolerance_rad is None:
            return context
        return torch.cat((context, self.search_state.range_context().to(context.dtype)), dim=-1)

    def _on_control_step_begin(self) -> None:
        pass

    def _range_rule(self, candidate, running):
        return candidate

    def _finish_certificate(self, certified, all_conditions):
        return certified

    def _potential_guidance(self, place):
        return place.real_closure_guidance()

    def _reset_after_lifecycle(self, ids) -> None:
        self.final_band_reference.reset(ids)
        self.certificate.reset(ids)

    def _reset_stage(self, ids) -> None:
        self.search_state.reset(ids)
        self.search_credit.reset(ids)
        self.search_closure.reset(ids)


    def _init_search(self, env, cfg) -> None:
        """The place search's state (mdp/contact_place_state.py): the hand's cooked collision hulls on the articulation's
        bodies, the five pad bodies and the palm, the selected targets' reference pads and palmar normals (in the reset's
        slot order) and the palm's column among the hand/object sensors."""
        import numpy as np

        from manipulation.tasks.functional_grasping.stages.pose_search.search import hand_part_index
        from manipulation.tasks.functional_grasping.stages.pose_search.search import load_hand_collision_hulls
        from manipulation.tasks.functional_grasping.stages.pose_search.search import pad_centres_local
        from manipulation.tasks.functional_grasping.stages.pose_search.search import reference_grasp_features
        from manipulation.tasks.functional_grasping.stages.pose_search.tools.check_task_state import PoseSearchCheckState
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
        self.search_state = PoseSearchCheckState(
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


@configclass
class PoseSearchCheckTaskStateCfg(PoseSearchTaskStateCfg):
    class_type: type = PoseSearchCheckTaskState
    finger_loss_tolerance_ticks: int = 12
    closure_ramp_depth_m: float | None = None
    stop_load_limit: float | None = None
    stop_load_cost_rate: float = 0.0
    motor_against_stop_cost_rate: float = 0.0
    free_joint_range_tolerance_rad: float | None = None
    verification_hold_s: float = 0.0
    closeness_distance_scale: float | None = None
