"""The lift command's target height T.

The actor's ``lift_command`` column is (T - z_obj_measured) / 0.30 m clamped to [-1, 2] (lift.remaining_height_column;
observations.py). Since the training's schema 149 (lift.LiftState.bind_targets; the user 2026-11-30: "用基座高度这样相对
固定") T = the robot base's world height + H, H the episode's lift command (EpisodeSpec.lift_height_m; training draws it
from U(25, 35 cm)), bound at the start and fixed for the episode: no C anchor, no re-anchoring. Both sources of
evalbench.core.types.LiftCommandSource therefore give the same T:

* ``native_true_t`` - the native judge machine's T (lift.LiftState.height_target), read from the judge;
* ``deployable`` - ``DeployableLift``: the same T from what the robot knows, its own base height (the episode's
  table-height draw moves the FR3 base by -dh, core/mdp/arm_reset.py; the judge's robot_base_height_m reads the same
  root pose) and H (``lift_target``, computed by the stacks at the episode start). Nothing is estimated (until schema
  149 a C-hat / T-hat from the hand's press torque and the palm band stood in for the simulator's C).
"""
from __future__ import annotations

import torch


def lift_target(height_m: torch.Tensor, base_z_m: torch.Tensor) -> torch.Tensor:
    """T [m] (world z) of episodes with lift command H ``height_m`` and the robot base's world height ``base_z_m``
    (the start's root pose)."""
    return base_z_m + height_m


class DeployableLift:
    """T = the robot base's height + H of ``num_lanes`` lanes (module docstring)."""

    def __init__(self, num_lanes: int, device="cpu") -> None:
        self.device = torch.device(device)
        self.target = torch.zeros(int(num_lanes), device=self.device)

    def reset(self, lanes, target_m: torch.Tensor) -> None:
        """New episodes on ``lanes`` with their T [m] (``lift_target``)."""
        ids = torch.as_tensor(lanes, dtype=torch.long, device=self.device)
        self.target[ids] = target_m.to(self.target)

    def update(self) -> torch.Tensor:
        """This control step's T (N,) [m]: fixed for the episode."""
        return self.target


__all__ = ["DeployableLift", "lift_target"]
