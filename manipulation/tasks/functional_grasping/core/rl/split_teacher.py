"""The D2 ownership teacher: supervised training of the actor's split head inside PPO's minibatches (2026-11-07).

Per PPO minibatch (the actor's update forward leaves its latent, head inputs, observations and masks in
``actor.update_cache``): the split head's load logits from the DETACHED latent and the split state, the label
``load_label(distal Object + Table force)`` of the split_teacher group (simulation truth, never an actor input), loss =
binary cross-entropy + ``highpass_weight`` x the mean |FIR high-pass| of the estimate along each trajectory (the hand
high-pass FIR's 4 Hz cutoff; windows inside one trajectory only). A step without a label (a contact-fault tick) enters
neither term (no window touching it); both means are over every rank's labelled entries and windows (global counts,
12-18: until then per rank, then the ranks weighted equally). Its own Adam on the split head's parameters only, its own
gradient clip, gradients summed across ranks (each rank's loss its share of the global mean), no update at all on a
minibatch without a label on any rank; the head's gradients are None again before PPO's backward, so PPO's
gradient reduction and clipping never see them. Runs from the optimizer's zero_grad hook, after PPO's forward of the
same minibatch (core/rl/ppo.py).

The FIR (60 Hz line, 2026-11-15): the hand FIR's cutoff in Hz at the run's control rate, its span cut to fit one
16-step trajectory - at 20 Hz the hand FIR itself (9 taps, 0.4 s), at 60 Hz 15 taps over 0.23 s (the hand FIR's 25 taps
over 0.4 s are longer than a 16-step trajectory, 0.27 s, and would leave no window): a softer 4 Hz high-pass (|1 - L| at
4 / 6 / 8 Hz: 0.38 / 0.68 / 0.88 against the 20 Hz kernel's 0.49 / 0.87 / 0.99) over 2 windows per full trajectory.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..constants import POLICY_FREQUENCY_HZ
from .model.d2 import SPLIT_GROUP, TEACHER_GROUP
from .sequence_storage import SEQUENCE_LENGTH, unpad
from .split_head import load_label

# The hand FIR (the former hand smoothness high-pass, 2026-11-15): its low-pass cutoff [Hz], 0.4 x Nyquist at the 20 Hz
# rate the recipe was set at, and its span from the first to the last tap [s] (9 taps at 20 Hz, 25 at 60 Hz).
HAND_CUTOFF_HZ = 4.0
FIR_SPAN_S = 0.4


def fir_half_width(frequency_hz: float) -> int:
    """Taps on each side of the hand FIR's centre that span FIR_SPAN_S at this control rate: 4 at 20 Hz, 12 at 60 Hz."""
    steps = FIR_SPAN_S / 2.0 * frequency_hz
    count = round(steps)
    if not math.isfinite(steps) or count < 1 or abs(steps - count) > 1.0e-9:
        raise ValueError(f"Half the FIR span ({FIR_SPAN_S / 2.0} s) is not a whole number of control steps at "
                         f"{frequency_hz} Hz.")
    return count


def lowpass_taps(*, cutoff_hz: float, frequency_hz: float, half_width: int) -> torch.Tensor:
    """The normalized Hamming-windowed sinc low-pass of ``2 half_width + 1`` taps with its cutoff in Hz at this control
    rate (unit DC gain)."""
    if type(half_width) is not int or half_width < 1:
        raise ValueError("The FIR needs a positive integer half width.")
    if not (math.isfinite(cutoff_hz) and math.isfinite(frequency_hz) and 0.0 < cutoff_hz < frequency_hz / 2.0):
        raise ValueError(f"The FIR cutoff {cutoff_hz} Hz must lie between 0 and the Nyquist frequency of "
                         f"{frequency_hz} Hz.")
    k = torch.arange(-half_width, half_width + 1, dtype=torch.float64)
    cutoff = 2.0 * cutoff_hz / frequency_hz  # of the Nyquist frequency
    taps = cutoff * torch.sinc(cutoff * k) * (0.54 + 0.46 * torch.cos(math.pi * k / half_width))
    return taps / taps.sum()


def highpass(values: torch.Tensor, *, cutoff_hz: float, frequency_hz: float, half_width: int) -> torch.Tensor:
    """Identity minus the low-pass along the step axis of (..., T, J) values: (..., T - 2 half_width, J)."""
    width = 2 * half_width + 1
    low = lowpass_taps(cutoff_hz=cutoff_hz, frequency_hz=frequency_hz, half_width=half_width).to(values)
    windows = values.unfold(-2, width, 1)  # (..., T - 2H, J, 2H + 1)
    return values[..., half_width:values.shape[-2] - half_width, :] - (windows * low).sum(-1)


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


def trajectory_highpass_sums(estimate: torch.Tensor, steps, masks: torch.Tensor, labelled: torch.Tensor, *,
                             frequency_hz: float = POLICY_FREQUENCY_HZ) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The summed mean-over-joints |high-pass| of an unpadded (T, lanes, J) estimate over the windows inside one
    trajectory whose every step has a label (``labelled``: unpadded (T, lanes, 1) bool), and their count (device
    tensors, no host read), at the control rate ``frequency_hz`` (the run's); None when a trajectory is shorter than the
    FIR (a shape, the same on every rank)."""
    half = teacher_half_width(frequency_hz)
    width = 2 * half + 1
    if masks.shape[0] < width:
        return None
    padded = repad(estimate, steps, masks).transpose(0, 1)                 # (trajectories, T, J)
    residual = highpass(padded, cutoff_hz=HAND_CUTOFF_HZ, frequency_hz=frequency_hz,
                        half_width=half)                                   # (trajectories, T - 2H, J)
    valid = masks.to(torch.bool) & repad(labelled, steps, masks)[..., 0]   # (T, trajectories)
    inside = valid.T.unfold(1, width, 1).all(-1).to(residual)              # (trajectories, T - 2H)
    return (residual.abs().mean(-1) * inside).sum(), inside.sum()


class SplitTeacher:
    """``step_minibatch``: the loss over the labelled steps and the label-complete windows of every rank, normalised by
    their global counts (one all-reduce of the two counts; the gradients are then summed over the ranks), and no update
    - neither parameters nor Adam's moments and step - when the minibatch holds no label on any rank (a device-side
    blend, no host read). The metrics are pooled sums and counts over the update's minibatches and the ranks."""

    def __init__(self, actor, *, distributed: bool = False, world_size: int = 1) -> None:
        self.actor = actor
        self.config = actor.split_config
        self.head = actor.split_head
        self.parameters = list(self.head.parameters())
        # Capturable on CUDA: Adam's step counter on the device, so a globally empty minibatch can leave it unchanged
        # without a host read (on the CPU the counter is a CPU tensor anyway).
        self.optimizer = torch.optim.Adam(self.parameters, lr=self.config.learning_rate,
                                          capturable=self.parameters[0].is_cuda)
        self.distributed = bool(distributed)
        self.world_size = int(world_size)
        self._sums: torch.Tensor | None = None
        self._minibatches = 0

    def contract(self) -> dict:
        return {"kind": TEACHER_KIND, "label_group": TEACHER_GROUP, "input_group": SPLIT_GROUP,
                "head": self.config.contract(), "trunk_gradient": False, "ppo_optimizer": False,
                "highpass": {"fir_half_width": TEACHER_HALF_WIDTH, "cutoff_hz": HAND_CUTOFF_HZ,
                             "policy_frequency_hz": POLICY_FREQUENCY_HZ,
                             "scope": "inside_one_trajectory_of_the_minibatch_label_complete"},
                "normalisation": "global_labelled_entries_and_windows_over_ranks"}

    def _state(self) -> list[torch.Tensor]:
        """The parameters, Adam's moments and step counters (zeros before Adam's first step: its initial state)."""
        tensors = []
        for param in self.parameters:
            state = self.optimizer.state.get(param, {})
            tensors += [param.detach(), state.get("exp_avg", torch.zeros_like(param)),
                        state.get("exp_avg_sq", torch.zeros_like(param)),
                        state.get("step", torch.zeros((), dtype=torch.float32, device=param.device))]
        return tensors

    def step_minibatch(self, valid: torch.Tensor | None = None) -> None:
        """``valid``: the minibatch's (steps, lanes) bool outside the discarded episodes (SAPG's ``current_valid``,
        core/rl/sapg.py; None: every step), the others treated like unlabelled steps."""
        cache = self.actor.update_cache
        self.actor.update_cache = None
        if cache is None:
            return
        masks = cache["masks"]
        steps = masks.T.nonzero(as_tuple=True)
        latent = cache["latent"].detach()
        state = cache["head_obs"][SPLIT_GROUP].to(latent)
        load_n = unpad(cache["obs"][TEACHER_GROUP], steps, len(masks)).to(latent)
        # A step without a label (negative: its tick had a contact fault, core/mdp/split_observations.NO_LABEL_N) is
        # left out of the cross-entropy and of every high-pass window.
        labelled = (load_n >= 0.0).all(dim=-1, keepdim=True)
        if valid is not None:
            labelled = labelled & valid.reshape(labelled.shape)
        weight = labelled.to(latent.dtype).expand_as(load_n)
        target = load_label(torch.where(labelled, load_n, 0.0), self.config)
        logits = self.head.logits(latent, state)
        bce_sum = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weight).sum()
        estimate = torch.sigmoid(logits)
        smooth = trajectory_highpass_sums(estimate, steps, masks, labelled)
        smooth_sum, windows = smooth if smooth is not None else (bce_sum.new_zeros(()), bce_sum.new_zeros(()))
        # The global counts of labelled entries and label-complete windows (every rank, every minibatch).
        counts = torch.stack((weight.sum(), windows.to(weight.dtype)))
        if self.distributed:
            torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
        bce = bce_sum / counts[0].clamp_min(1.0)
        highpass_term = smooth_sum / counts[1].clamp_min(1.0)
        loss = bce if self.config.highpass_weight == 0 else bce + self.config.highpass_weight * highpass_term
        for param in self.parameters:
            param.grad = None
        loss.backward()
        if self.distributed:
            # Each rank's loss is its share of the global mean: the gradient of the global loss is the sum.
            grads = torch.cat([param.grad.reshape(-1) for param in self.parameters])
            torch.distributed.all_reduce(grads, op=torch.distributed.ReduceOp.SUM)
            offset = 0
            for param in self.parameters:
                param.grad.copy_(grads[offset:offset + param.numel()].view_as(param))
                offset += param.numel()
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.config.max_grad_norm)
        before = [value.clone() for value in self._state()]
        self.optimizer.step()
        for param in self.parameters:
            param.grad = None
        with torch.no_grad():
            # A minibatch without a label on any rank leaves the head and Adam exactly as they were (a device-side
            # select per tensor of the fixed head: no host read).
            empty = counts[0] == 0.0
            for value, old in zip(self._state(), before, strict=True):
                value.copy_(torch.where(empty, old, value))
            loaded = (target > 0.5).to(weight)
            agree = ((estimate > 0.5) == (target > 0.5)).to(weight)
            local = torch.stack((
                bce_sum.detach(), weight.sum(), smooth_sum.detach(), windows.to(weight.dtype),
                ((estimate - target).abs() * weight).sum(), (estimate * weight).sum(), (target * weight).sum(),
                (loaded * weight).sum(), (agree * weight).sum(), norm.detach().to(weight.dtype),
            )).double()
            self._sums = local if self._sums is None else self._sums + local
            self._minibatches += 1

    def finish_update(self) -> dict[str, float]:
        """This update's metrics pooled over its minibatches and the ranks (one all-reduce of the sums on every rank,
        so PPO's mean over the ranks leaves them unchanged): the cross-entropy and the label means per labelled entry,
        the high-pass per label-complete window, the loss their weighted sum, the gradient norm per minibatch."""
        if self._sums is None:
            return {}
        sums, minibatches = self._sums, self._minibatches
        self._sums, self._minibatches = None, 0
        if self.distributed:
            torch.distributed.all_reduce(sums, op=torch.distributed.ReduceOp.SUM)
            sums = sums / torch.tensor([1.0] * 9 + [self.world_size], dtype=sums.dtype, device=sums.device)
        entries, windows = sums[1].clamp_min(1.0), sums[3].clamp_min(1.0)
        bce, highpass_term = sums[0] / entries, sums[2] / windows
        values = torch.stack((bce + self.config.highpass_weight * highpass_term, bce, highpass_term,
                              sums[4] / entries, sums[5] / entries, sums[6] / entries, sums[7] / entries,
                              sums[8] / entries, sums[9] / minibatches)).cpu().tolist()
        return dict(zip(METRIC_NAMES, values))

    def state_dict(self) -> dict:
        return {"optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        if set(state) != {"optimizer"}:
            raise ValueError("The split teacher state holds exactly its optimizer")
        self.optimizer.load_state_dict(state["optimizer"])


__all__ = ["METRIC_NAMES", "TEACHER_HALF_WIDTH", "TEACHER_KIND", "SplitTeacher", "repad", "teacher_half_width",
           "trajectory_highpass_sums"]
