"""The place search's terminal frozen-command verification (gpt-6-astra round 37, 2026-10-19).

The place certificate (possession S2, force closure, rest compatibility and, with the stop rule, stop support on every
tick of a 0.2 s window; mdp/contact_place.py) only makes a provisional candidate. From the control step whose end
certifies it, the environment holds the commands for ``required_steps`` control steps: the episode's actions are
replaced by zeros, the controllers' zero-increment path - the held base pose command, hand joint targets and
feed-forward torques stay as they are, as scripts/manipulation/place_pool_validate.py holds a harvested candidate; the
simulation is not touched. Every failure rule stays active (an overload, a severe hand/table collision or the
two-finger rule ends the episode as before). The success fires only at the hold's last control step and only where the
certificate holds there - its whole window of ticks lies within the hold's final 0.2 s; a hold that completes without
it is a rejection (its own ending and reward term, -5 like the other unsuccessful endings, the potential not kept). The
search keeps its budget: an environment in a hold does not time out, and the episode's length is the search budget plus
the hold.

Why (logs/training/place_search_20261014, scripts/hold_pair.py): replaying the stop-legal arm's successes with frozen
commands, 18 % overloaded within the second after the 0.2 s certificate (404: 46 %; the stop-braced control: 2 %) -
the thumb's distal force creeping to the 25 N sustained limit - while a force margin on the certificate window did not
separate them (it kept 87 % of the holds that passed and 73 % of those that overloaded). Only a held test certifies
holdability.

PPO: the hold's actions are not the policy's. The context shows the critic the hold (``PLACE_VERIFICATION_COLUMNS``)
and the actor's losses leave the hold's steps out (agents/ppo.py, the control mask); their rewards and values stay in
the returns.
"""

from __future__ import annotations


from collections.abc import Sequence

import torch

# The context's columns appended with the verification (mdp/contact_place.PLACE_CONTEXT_COLUMNS): whether the
# environment's next action is frozen, and the share of the hold already done.
PLACE_VERIFICATION_COLUMNS = ("verification_active", "verification_elapsed")
PLACE_VERIFICATION_KIND = 'terminal_frozen_command_hold_then_certificate_window'


def place_verification_contract(hold_s: float, window_s: float, rejection_reward: float) -> dict:
    """The training contract's record of the verification (agents/checkpoint_runner.py); ``rejection_reward`` is the
    place_verification_rejected reward term's weight (gpt-6-astra round 38: -5, the unsuccessful endings' scale - a
    free rejection would let a transient certificate keep the hold record and dodge the time-out's -5)."""
    return {"kind": PLACE_VERIFICATION_KIND, "hold_s": float(hold_s), "search_budget": "episode_length_less_the_hold",
            "final_window_s": float(window_s), "control": "zero_increment_frozen_base_hand_feedforward_commands",
            "success": "certificate_at_the_hold_last_control_step", "incomplete": "rejection_ending",
            "rejection_reward": float(rejection_reward), "rejection_potential": "zero_no_bootstrap",
            "failures": "unchanged_during_the_hold", "critic": list(PLACE_VERIFICATION_COLUMNS),
            "actor_losses": "hold_steps_masked_before_the_likelihood_ratio"}


class FrozenCommandVerification:
    """Per-environment state of the frozen-command hold, advanced once per control step at its end (``advance``)."""

    def __init__(self, num_envs: int, device: str | torch.device, *, required_steps: int, search_steps: int) -> None:
        if isinstance(required_steps, bool) or not isinstance(required_steps, int) or required_steps < 1:
            raise ValueError("The verification hold needs at least one control step.")
        if isinstance(search_steps, bool) or not isinstance(search_steps, int) or search_steps < 1:
            raise ValueError("The place search needs a search budget of at least one control step.")
        self.required_steps = required_steps
        self.search_steps = search_steps

        def zeros(dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(num_envs, dtype=dtype, device=device)

        # The hold runs: the environment's next action is frozen.
        self.active = zeros(torch.bool)
        # Control steps of the hold completed.
        self.elapsed = zeros(torch.long)
        # This control step's endings: verified successes, completed holds without the certificate, and time-outs (the
        # search budget run out outside a hold).
        self.success = zeros(torch.bool)
        self.rejected = zeros(torch.bool)
        self.time_out = zeros(torch.bool)
        # The episode: a provisional candidate reached, and the control step (since the reset) that reached it.
        self.entered = zeros(torch.bool)
        self.entry_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self._step: int | None = None

    def reset(self, ids: Sequence[int] | torch.Tensor | slice) -> None:
        for value in (self.active, self.elapsed, self.success, self.rejected, self.time_out, self.entered):
            value[ids] = 0
        self.entry_step[ids] = -1

    def advance(self, step: int, *, candidate: torch.Tensor, failed: torch.Tensor,
                episode_steps: torch.Tensor) -> None:
        """The control step ``step``'s end (a repeated ``step`` does nothing): ``candidate`` the certificate at this end
        (bool, N), ``failed`` a failure latched (bool, N), ``episode_steps`` the control steps since the reset, this one
        included (N). A hold that started at the end of step k finishes at the end of step k + required_steps."""
        if step == self._step:
            return
        self._step = step
        candidate, failed = candidate.to(torch.bool), failed.to(torch.bool)
        was_active = self.active.clone()
        elapsed = self.elapsed + was_active.long()
        finishing = was_active & (elapsed >= self.required_steps)
        entering = ~was_active & candidate & ~failed
        self.success.copy_(finishing & candidate & ~failed)
        self.rejected.copy_(finishing & ~candidate & ~failed)
        # A hold never counts against the search budget; the episode's length (budget + hold) caps everything else. A
        # failure at the deadline is that failure, not a time-out.
        exempt = was_active | entering | failed
        self.time_out.copy_(((episode_steps >= self.search_steps) & ~exempt)
                            | ((episode_steps >= self.search_steps + self.required_steps) & ~finishing & ~failed))
        self.active.copy_((was_active & ~finishing) | entering)
        self.elapsed.copy_(torch.where(was_active & ~finishing, elapsed, torch.zeros_like(elapsed)))
        self.entry_step.copy_(torch.where(entering, episode_steps.to(self.entry_step.dtype), self.entry_step))
        self.entered |= entering

    def context(self, dtype: torch.dtype) -> torch.Tensor:
        """The critic's columns (PLACE_VERIFICATION_COLUMNS), (N, 2)."""
        return torch.stack((self.active.to(dtype), self.elapsed.to(dtype) / float(self.required_steps)), dim=-1)


__all__ = [
    "PLACE_VERIFICATION_COLUMNS",
    "PLACE_VERIFICATION_KIND",
    "FrozenCommandVerification",
    "place_verification_contract",
]
