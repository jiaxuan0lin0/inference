"""Contact PPO runner with SAPG blocks and the leader convergence stop."""

from __future__ import annotations

from manipulation.tasks.functional_grasping.core.constants import DISCOUNT
from manipulation.tasks.functional_grasping.core.rl.convergence_stop import (  # noqa: F401 - re-exported
    STOP_TARGET_MIN,
    STOP_UPDATES,
    ContactSapgStop,
    learn_until_converged,
)
from manipulation.tasks.functional_grasping.core.rl.runner import StageRunner
from manipulation.tasks.functional_grasping.core.rl.sapg import POLICY_BLOCK_GROUP

from . import contract


class ContactSapgRunner(StageRunner):
    STAGE_ID = "contact_sapg"

    def validate_train_cfg(self, train_cfg: dict) -> None:
        groups = train_cfg.get("obs_groups")
        critic = groups.get("critic") if isinstance(groups, dict) else None
        expected = ["policy_true", "feedforward_command", "final_band_pose_progress", "final_band_hand_progress",
                    "contact_critic_context", "object_shape", "sensor_context", "physics_context", POLICY_BLOCK_GROUP]
        if critic != expected:
            raise ValueError(f"Contact critic observation groups {critic} differ from the Contact critic inputs {expected}")
        if train_cfg.get("sapg") is None:
            raise ValueError("The SAPG Contact stage trains with train_cfg['sapg']")
        gamma = train_cfg.get("algorithm", {}).get("gamma", DISCOUNT)
        discount = self._task_env.cfg.actions.task_state.potential_discount
        if gamma != discount:
            raise ValueError(f"The Contact potential discounts with {discount}, PPO with gamma={gamma}: they must match.")

    @classmethod
    def build_stage_contract(cls, runner):
        return contract.build_stage_contract(runner)

    def training_contract(self):
        built = contract.build_training_contract(self)
        built.value["stop"] = ContactSapgStop.contract(self._stop_min_iteration())
        built.sources["stop"] = "core.rl.convergence_stop.ContactSapgStop"
        return built

    def _stop_min_iteration(self) -> int:
        return int(self.cfg.get("contact_stop_min_iteration", 0))

    def print_lanes(self) -> None:
        print(f"[CONTACT LANES] {self.alg.storage.num_envs} PPO training lanes per GPU in the SAPG blocks; the hand "
              f"mean high-pass replays the {len(self.alg.hand_command_smoothness.lane_ids)} smoothness lanes only.")

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Train until the stop rule holds (then save that iteration) or the budget ends."""
        learn_until_converged(self, super().learn, num_learning_iterations, init_at_random_ep_len,
                              min_iteration=self._stop_min_iteration())


__all__ = ["STOP_TARGET_MIN", "STOP_UPDATES", "ContactSapgRunner", "ContactSapgStop", "learn_until_converged"]
