"""The D2 ownership teacher: supervised training of the actor's split head inside PPO's minibatches (2026-11-07).

Per PPO minibatch (the actor's update forward leaves its latent, head inputs, observations and masks in
``actor.update_cache``): the split head's load logits from the DETACHED latent and the split state, the label
``load_label(distal Object + Table force)`` of the split_teacher group (simulation truth, never an actor input), loss =
binary cross-entropy + ``highpass_weight`` x the mean |FIR high-pass| of the estimate along each trajectory (the hand
high-pass FIR's 4 Hz cutoff; windows inside one trajectory only). Its own Adam on the split head's parameters only, its
own gradient clip, gradients averaged across ranks; the head's gradients are None again before PPO's backward, so PPO's
gradient reduction and clipping never see them. Runs from the optimizer's zero_grad hook, after PPO's forward of the
same minibatch (core/rl/ppo.py).

The FIR (60 Hz line, 2026-11-15): the hand FIR's cutoff in Hz at the run's control rate, its span cut to fit one
16-step trajectory - at 20 Hz the hand FIR itself (9 taps, 0.4 s), at 60 Hz 15 taps over 0.23 s (the hand FIR's 25 taps
over 0.4 s are longer than a 16-step trajectory, 0.27 s, and would leave no window): a softer 4 Hz high-pass (|1 - L| at
4 / 6 / 8 Hz: 0.38 / 0.68 / 0.88 against the 20 Hz kernel's 0.49 / 0.87 / 0.99) over 2 windows per full trajectory.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..constants import POLICY_FREQUENCY_HZ
from .hand_command_smoothness import HAND_CUTOFF_HZ, fir_half_width, highpass
from .model.d2 import SPLIT_GROUP, TEACHER_GROUP
from .sequence_storage import SEQUENCE_LENGTH, unpad
from .split_head import load_label


def teacher_half_width(frequency_hz: float, sequence_length: int = SEQUENCE_LENGTH) -> int:
    """The teacher FIR's half width: the hand FIR's at this control rate, at most what one trajectory of
    ``sequence_length`` steps holds (4 at 20 Hz, 7 at 60 Hz for 16 steps)."""
    return min(fir_half_width(frequency_hz), (int(sequence_length) - 1) // 2)


TEACHER_HALF_WIDTH = teacher_half_width(POLICY_FREQUENCY_HZ)

TEACHER_KIND = "d2_split_head_bce_soft_load_label_plus_trajectory_highpass_own_adam"
METRIC_NAMES = ("split_teacher_loss", "split_teacher_bce", "split_teacher_highpass", "split_teacher_abs_error",
                "split_teacher_estimate_mean", "split_teacher_label_mean", "split_teacher_loaded_share",
                "split_teacher_hard_accuracy", "split_teacher_grad_norm")


def repad(unpadded: torch.Tensor, steps, masks: torch.Tensor) -> torch.Tensor:
    """Inverse of sequence_storage.unpad: (T, lanes, ...) back to the padded trajectory layout (T, trajectories, ...)."""
    length, trajectories = masks.shape
    flat = unpadded.transpose(1, 0).reshape(-1, *unpadded.shape[2:])
    padded = unpadded.new_zeros((trajectories, length, *unpadded.shape[2:]))
    padded[steps] = flat
    return padded.transpose(1, 0)


def trajectory_highpass_l1(estimate: torch.Tensor, steps, masks: torch.Tensor, *,
                           frequency_hz: float = POLICY_FREQUENCY_HZ) -> torch.Tensor | None:
    """Mean |high-pass| of an unpadded (T, lanes, J) estimate over the windows that lie inside one trajectory, at the
    control rate ``frequency_hz`` (the run's)."""
    half = teacher_half_width(frequency_hz)
    width = 2 * half + 1
    if masks.shape[0] < width:
        return None
    padded = repad(estimate, steps, masks).transpose(0, 1)                 # (trajectories, T, J)
    residual = highpass(padded, cutoff_hz=HAND_CUTOFF_HZ, frequency_hz=frequency_hz,
                        half_width=half)                                   # (trajectories, T - 2H, J)
    inside = masks.T.unfold(1, width, 1).all(-1).to(residual)              # (trajectories, T - 2H)
    count = inside.sum()
    if not bool(count > 0):
        return None
    return (residual.abs().mean(-1) * inside).sum() / count


class SplitTeacher:

    def __init__(self, actor, *, distributed: bool = False, world_size: int = 1) -> None:
        self.actor = actor
        self.config = actor.split_config
        self.head = actor.split_head
        self.parameters = list(self.head.parameters())
        self.optimizer = torch.optim.Adam(self.parameters, lr=self.config.learning_rate)
        self.distributed = bool(distributed)
        self.world_size = int(world_size)
        self._sums: list[torch.Tensor] = []

    def contract(self) -> dict:
        return {"kind": TEACHER_KIND, "label_group": TEACHER_GROUP, "input_group": SPLIT_GROUP,
                "head": self.config.contract(), "trunk_gradient": False, "ppo_optimizer": False,
                "highpass": {"fir_half_width": TEACHER_HALF_WIDTH, "cutoff_hz": HAND_CUTOFF_HZ,
                             "policy_frequency_hz": POLICY_FREQUENCY_HZ,
                             "scope": "inside_one_trajectory_of_the_minibatch"}}

    def step_minibatch(self) -> None:
        cache = self.actor.update_cache
        self.actor.update_cache = None
        if cache is None:
            return
        masks = cache["masks"]
        steps = masks.T.nonzero(as_tuple=True)
        latent = cache["latent"].detach()
        state = cache["head_obs"][SPLIT_GROUP].to(latent)
        load_n = unpad(cache["obs"][TEACHER_GROUP], steps, len(masks)).to(latent)
        target = load_label(load_n, self.config)
        logits = self.head.logits(latent, state)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        estimate = torch.sigmoid(logits)
        smooth = trajectory_highpass_l1(estimate, steps, masks)
        loss = bce if smooth is None or self.config.highpass_weight == 0 else bce + self.config.highpass_weight * smooth
        for param in self.parameters:
            param.grad = None
        loss.backward()
        if self.distributed:
            grads = torch.cat([param.grad.reshape(-1) for param in self.parameters])
            torch.distributed.all_reduce(grads, op=torch.distributed.ReduceOp.SUM)
            grads /= self.world_size
            offset = 0
            for param in self.parameters:
                param.grad.copy_(grads[offset:offset + param.numel()].view_as(param))
                offset += param.numel()
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.config.max_grad_norm)
        self.optimizer.step()
        for param in self.parameters:
            param.grad = None
        with torch.no_grad():
            loaded = target > 0.5
            self._sums.append(torch.stack((
                loss.detach(), bce.detach(), (smooth.detach() if smooth is not None else bce.new_zeros(())),
                (estimate - target).abs().mean(), estimate.mean(), target.mean(), loaded.float().mean(),
                ((estimate > 0.5) == loaded).float().mean(), norm.detach().to(bce.dtype),
            )).double())

    def finish_update(self) -> dict[str, float]:
        """Rank means over this update's minibatches (PPO's loss reduction averages them across ranks)."""
        if not self._sums:
            return {}
        values = torch.stack(self._sums).mean(0).cpu().tolist()
        self._sums = []
        return dict(zip(METRIC_NAMES, values))

    def state_dict(self) -> dict:
        return {"optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        if set(state) != {"optimizer"}:
            raise ValueError("The split teacher state holds exactly its optimizer")
        self.optimizer.load_state_dict(state["optimizer"])


__all__ = ["METRIC_NAMES", "TEACHER_HALF_WIDTH", "TEACHER_KIND", "SplitTeacher", "repad", "teacher_half_width",
           "trajectory_highpass_l1"]
