"""Pose-search PPO with verification masking and conditional advantage weighting."""
from __future__ import annotations
import torch
from manipulation.tasks.functional_grasping.core.constants import DISCOUNT
from manipulation.tasks.functional_grasping.core.rl.runner import StageRunner
from manipulation.tasks.functional_grasping.core.checkpoint.schema import IncompatibleCheckpoint
from .advantage_scale import ADVANTAGE_SCALE_KIND, ConditionalAdvantageScale, conditional_advantage_scale_config
from .episode_noise import EPISODE_NOISE_KEY, EPISODE_NOISE_SCALES
from .search import SEARCH_CONTEXT_DIM
from .verification import PLACE_VERIFICATION_COLUMNS
from .metrics import log_console
from . import contract

class PoseSearchRunner(StageRunner):
    STAGE_ID = "pose_search"
    TASK_LOGGER = True
    SEARCH_READOUTS = True
    STATE_SECTIONS = ("advantage_weighting",)

    def validate_train_cfg(self, train_cfg: dict) -> None:
        groups = train_cfg.get("obs_groups")
        critic = groups.get("critic") if isinstance(groups,dict) else None
        expected = ["policy", "feedforward_command", "final_band_pose_progress", "final_band_hand_progress",
                    "search_context", "object_shape", "episode_noise_scale"]
        if critic != expected:
            raise ValueError(f"Pose-search critic groups {critic} differ from {expected}")
        actor = groups.get("actor") if isinstance(groups,dict) else None
        expected_actor = ["policy","feedforward_command","search_context","object_shape","episode_noise_scale"]
        if actor != expected_actor:
            raise ValueError(f"Pose-search actor groups {actor} differ from {expected_actor}")
        gamma = train_cfg.get("algorithm",{}).get("gamma",DISCOUNT)
        discount = self._task_env.cfg.actions.task_state.potential_discount
        if gamma != discount:
            raise ValueError(f"The pose-search potential discounts with {discount}, PPO with gamma={gamma}.")
        width = tuple(self._task_env.observation_manager.group_obs_dim["search_context"])
        expected_width = (SEARCH_CONTEXT_DIM + len(PLACE_VERIFICATION_COLUMNS),)
        if width != expected_width:
            raise ValueError(f"Pose-search context width {width} differs from {expected_width}; range columns are excluded.")

    def configure_logger(self) -> None:
        self.logger.console = log_console
        self.logger.place_tick_s = float(self._task_env.physics_dt)
        self.logger.place_step_s = float(self._task_env.step_dt)

    def after_smoothness(self, train_cfg: dict) -> None:
        verifying = self._task_env.cfg.actions.task_state.verification_hold_s > 0.0
        self.alg.actor_loss_mask = ("search_context",SEARCH_CONTEXT_DIM) if verifying else None
        scale_config = conditional_advantage_scale_config(train_cfg)
        if scale_config is not None:
            critic = self.alg.critic
            if critic.noise_projection is None:
                raise ValueError("The advantage scale needs the critic's episode noise projection.")

            def scale_features(observations, _critic=critic):
                with torch.no_grad():
                    hidden = _critic.hidden_output(observations)
                    hidden = torch.cat((hidden,observations[EPISODE_NOISE_KEY].to(hidden).log()),dim=-1)
                return hidden.detach()

            self.alg.advantage_weighting = ConditionalAdvantageScale(
                scale_features,critic.hidden_output_dim()+1,scale_config,self.device,distributed=self.is_distributed)

    @classmethod
    def build_stage_contract(cls, runner):
        return contract.build_stage_contract(runner)

    @classmethod
    def build_model_input_contract(cls, runner):
        built = super().build_model_input_contract(runner)
        noise = {"group": EPISODE_NOISE_KEY, "values": list(EPISODE_NOISE_SCALES)}
        return contract.Built({**built.value,
            "actor": {"std_scale": {**noise, "enters": "std_vector_multiplier_outside_the_network"}},
            "critic": {"noise_projection": {**noise,
                "enters": "log_scale_first_hidden_layer_projection_not_the_fused_observation"}}},
            {**built.sources, "actor.std_scale": "agent.actor.exploration_scale_group",
             "critic.noise_projection": "agent.critic.exploration_scale_group"})

    def training_contract(self):
        return contract.build_training_contract(self)

    def state_dict(self) -> dict:
        state = super().state_dict()
        weighting = self.alg.advantage_weighting
        state["advantage_weighting"] = None if weighting is None else weighting.state_dict()
        return state

    def validate_state(self, state: dict, amendments) -> None:
        super().validate_state(state, amendments)
        saved = state["advantage_weighting"]
        if self.alg.advantage_weighting is None:
            if saved is not None:
                raise IncompatibleCheckpoint("Unexpected advantage weighting state")
        elif not isinstance(saved, dict) or saved.get("kind") != ADVANTAGE_SCALE_KIND:
            raise IncompatibleCheckpoint("The checkpoint advantage weighting state is missing or of another kind")

    def load_state(self, state: dict, amendments) -> None:
        if self.alg.advantage_weighting is not None:
            self.alg.advantage_weighting.load_state_dict(state["advantage_weighting"])
        super().load_state(state, amendments)

    def print_lanes(self) -> None:
        print(f"[POSE SEARCH LANES] {self.alg.storage.num_envs} PPO training lanes per GPU; the hand command "
              f"smoothness replays the {len(self.alg.hand_command_smoothness.lane_ids)} smoothness lanes only.")
