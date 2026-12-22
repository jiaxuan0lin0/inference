"""The table force cost of the FR3-mounted hand (the user 12-01, with the arm's implicit joint PD; in place of the arm
controller's table clamp of exp/fr3-table-clamp-20261127 and its cost).

Per physics tick the measured table force's excess at the most-pressing watched body - the hand bodies and the arm /
bracket bodies, the per-body table forces the task state samples every tick (no other sensor read) - above the cap,
``max_b (F_b - F_cap)^+`` [N]; the control step's mean over its ticks is the reward term's rate
(rewards.table_force_excess_cost, weight -TABLE_FORCE_EXCESS_COST_RATE per N s, the clamp cost's price).

Per sampled tick table_force_excess_step inside the stage's fused safety tick (safety_tick.py): the tick's excess, its
share of the step's mean (restarted by the step's first sample) and the per-environment log (charged ticks, excess sum)
that ``drain`` reads once per update.

A non-finite body force (a physics fault) is read as core/sensing/safety.py reads it - NaN and -Inf as 0, +Inf as the
hand/table instant limit (``nonfinite_force_n``) - so the reward and the log stay finite; the input itself is not
changed, and the safety's update latches the episode's ending on the raw sample (its invalid bit). Finite forces keep
the formula above.
"""

from __future__ import annotations

import math

import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch

# No contracted multiply-adds: the stage's fused safety tick (safety_tick.py) compiles this module's funcs the same way.
wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def table_force_excess_step(
    n: int, peak: float, cap: float, weight: float, first: int, step_excess: wp.array(dtype=wp.float32),
    log: wp.array2d(dtype=wp.float64),
):
    """Environment ``n``'s tick from its sanitized peak table force ``peak`` [N] (max(0, max_b F_b) as
    table_force_excess_kernel reads it): ``step_excess`` += ``weight`` (peak - cap)^+ (set on the step's ``first``
    sample); a charged tick adds (1, excess) to ``log``."""
    excess = wp.max(peak - cap, 0.0)
    if first != 0:
        step_excess[n] = weight * excess
    else:
        step_excess[n] = step_excess[n] + weight * excess
    if excess > 0.0:
        log[n, 0] = log[n, 0] + wp.float64(1.0)
        log[n, 1] = log[n, 1] + wp.float64(excess)


@wp.kernel
def table_force_excess_kernel(
    forces: wp.array2d(dtype=wp.float32), cap: float, nonfinite_force: float, weight: float, first: int,
    step_excess: wp.array(dtype=wp.float32), log: wp.array2d(dtype=wp.float64),
):
    """``forces`` (N, bodies) the tick's table forces [N]: table_force_excess_step on max(0, max_b F_b), a non-finite
    F_b read as ``nonfinite_force`` where +Inf, else 0 (the safety's sanitisation)."""
    n = wp.tid()
    peak = float(0.0)
    for b in range(forces.shape[1]):
        force = forces[n, b]
        if not wp.isfinite(force):
            if force > 0.0:
                force = nonfinite_force
            else:
                force = 0.0
        peak = wp.max(peak, force)
    table_force_excess_step(n, peak, cap, weight, first, step_excess, log)


def reference_table_force_excess(forces: torch.Tensor, cap: float, nonfinite_force: float) -> torch.Tensor:
    """Torch reference of one tick's excess: (N, bodies) -> (N,) [N] (non-finite forces read as the kernel reads
    them)."""
    forces = torch.nan_to_num(forces, nan=0.0, posinf=nonfinite_force, neginf=0.0)
    return (forces.amax(-1).clamp_min(0.0) - cap).clamp_min(0.0)


class TableForceExcess:
    """The table force excess of the control step (``step_excess``, (N,) [N]: the mean over its sampled ticks) and its
    per-update log. ``begin_control_step`` at the step's start, ``sample`` at every sampled tick with the watched bodies'
    table forces. ``nonfinite_force_n``: the force a +Inf sample reads (the safety's hand/table instant limit)."""

    def __init__(self, num_envs: int, device, cap_n: float, ticks_per_step: int, nonfinite_force_n: float) -> None:
        if not cap_n >= 0.0:
            raise ValueError(f"The table force cap must be a force >= 0 N; got {cap_n}.")
        if not math.isfinite(nonfinite_force_n) or nonfinite_force_n < 0.0:
            raise ValueError(f"A non-finite table force must read a finite force >= 0 N; got {nonfinite_force_n}.")
        self.cap_n = float(cap_n)
        self.nonfinite_force_n = float(nonfinite_force_n)
        self._weight = 1.0 / int(ticks_per_step)
        self.step_excess = torch.zeros(num_envs, device=device)
        # float64: a huge finite force must not turn the update's sum into Inf (review 12-01 round 3).
        self._log = torch.zeros(num_envs, 2, dtype=torch.float64, device=device)
        self.log_ticks = 0
        self._first = 1
        self._launch = CachedLaunch(table_force_excess_kernel, device) if torch.device(device).type == "cuda" else None

    def begin_control_step(self) -> None:
        self._first = 1

    def sample(self, forces: torch.Tensor) -> None:
        args = (forces, self.cap_n, self.nonfinite_force_n, self._weight, self._first, self.step_excess, self._log)
        if self._launch is not None:
            self._launch(self.step_excess.shape[0], args)
        else:
            wp.launch(table_force_excess_kernel, dim=self.step_excess.shape[0], device=str(self.step_excess.device),
                      inputs=[wp.from_torch(value) if isinstance(value, torch.Tensor) else value for value in args])
        self._first = 0
        self.log_ticks += 1

    def clear(self) -> None:
        self._log.zero_()
        self.log_ticks = 0

    def drain(self) -> dict[str, list[float]]:
        """The update's [sum, count] pairs over the environment ticks (one device-to-host copy): ``charged_share`` the
        share of ticks above the cap, ``excess_n`` the mean excess over them [N], ``mean_excess_n`` the mean excess over
        every tick [N] (the cost's measure: times the rate the mean cost per environment-second)."""
        charged, excess = self._log.sum(0).cpu().tolist()
        samples = float(self.log_ticks * self._log.shape[0])
        self.clear()
        return {"Metrics/table_force_excess/charged_share": [charged, samples],
                "Metrics/table_force_excess/excess_n": [excess, charged],
                "Metrics/table_force_excess/mean_excess_n": [excess, samples]}


__all__ = ["TableForceExcess", "reference_table_force_excess", "table_force_excess_kernel"]
