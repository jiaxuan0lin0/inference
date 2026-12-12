
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from ..constants import POLICY_FREQUENCY_HZ
from ..control.command_filter import replay_executed_requests, validate_command_ema_weight
from .model.action_mapping import ACTION_DIM, FEEDFORWARD_ACTION_DIM, action_layout_of_width, clip_command, sqrt_normalize

HAND_MEAN_HIGHPASS_KIND = "mean_hand_drive_request_fir_highpass_l1_budget"
# The filters and the averaging window are physical (user 2026-11-15, the 60 Hz line): the same command signal costs the
# same at any control rate. A request is one control step's bounded command u in [-1, 1], which moves the target by
# u x (velocity limit x control step): u is the commanded speed over the speed limit (for the feed-forward: the torque
# rate over Kp x the velocity limit; for the wrist: the speed over its speed limit), so every rate samples one signal of
# time u(t). The high-pass residual of a FIR with a fixed cutoff in Hz and a fixed span in seconds samples one filtered
# signal, and its mean |.| over a window of fixed seconds is a time average: the tolerance (0.15 of the speed limit for
# the hand, 0.05 for the wrist) is the same mean high-frequency command speed at every rate. Not exactly equal: the
# kernel is sampled more densely at a higher rate (tests/.../test_hand_command_smoothness.py measures 20 vs 60 Hz).
# The scored requests are the EXECUTED ones (kl_b3 study, 2026-11-23): the action terms pass every bounded request through
# the command filter (core/control/command_filter.py, an EMA outside the network as SimToolReal / Dex-X / DeXtreme
# smooth their commands), and the loss replays each window's requests through the same filter from the lane's recorded
# filter state, so the budget charges what the actuators are sent and does not force the recurrence to low-pass its own
# output.
# The hand requests' low-pass cutoff [Hz]: 0.4 x Nyquist at the 20 Hz rate the recipe was set at.
HAND_CUTOFF_HZ = 4.0
# The FIR's span from its first to its last tap [s]: the recipe's 9 taps at 20 Hz; 25 at 60 Hz.
FIR_SPAN_S = 0.4
HAND_JOINTS = ACTION_DIM - 6
METRIC_NAMES = ("hand_highpass_l1_cost", "hand_highpass_l1_objective", "hand_highpass_l1_active",
                "hand_highpass_l1_r_mean", "hand_highpass_l1_r_p90_rankmean", "hand_highpass_l1_grad_norm_rankmean",
                "hand_highpass_l1_endpoints_per_lane", "hand_highpass_l1_cost_position",
                "hand_highpass_l1_cost_feedforward", "hand_highpass_l1_active_position",
                "hand_highpass_l1_active_feedforward",
                "wrist_highpass_l1_cost", "wrist_highpass_l1_objective", "wrist_highpass_l1_active",
                "wrist_highpass_l1_r_mean", "wrist_highpass_l1_cost_translation",
                "wrist_highpass_l1_cost_rotation", "wrist_highpass_l1_active_translation",
                "wrist_highpass_l1_active_rotation")


def whole_control_steps(duration_s: float, frequency_hz: float, what: str) -> int:
    """``duration_s`` in control steps at ``frequency_hz``; raises unless it is a positive whole number of steps."""
    if not (math.isfinite(duration_s) and math.isfinite(frequency_hz) and duration_s > 0.0 and frequency_hz > 0.0):
        raise ValueError(f"{what} needs a positive duration and control rate; got {duration_s} s at {frequency_hz} Hz.")
    steps = duration_s * frequency_hz
    count = round(steps)
    if count < 1 or abs(steps - count) > 1.0e-9:
        raise ValueError(f"{what} ({duration_s} s) is not a whole number of control steps at {frequency_hz} Hz.")
    return count


def fir_half_width(frequency_hz: float) -> int:
    """Taps on each side of the FIR's centre that span FIR_SPAN_S at this control rate: 4 at 20 Hz, 12 at 60 Hz."""
    return whole_control_steps(FIR_SPAN_S / 2.0, frequency_hz, "Half the FIR span")


def window_steps(window_s: float, frequency_hz: float) -> int:
    """The averaging window in control steps (centres) at this control rate."""
    return whole_control_steps(window_s, frequency_hz, "The hand high-pass window")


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


def highpass(requests: torch.Tensor, *, cutoff_hz: float, frequency_hz: float, half_width: int) -> torch.Tensor:
    """Identity minus the low-pass along the step axis of (..., T, J) requests: (..., T - 2 half_width, J)."""
    width = 2 * half_width + 1
    low = lowpass_taps(cutoff_hz=cutoff_hz, frequency_hz=frequency_hz, half_width=half_width).to(requests)
    windows = requests.unfold(-2, width, 1)  # (..., T - 2H, J, 2H + 1)
    return requests[..., half_width:requests.shape[-2] - half_width, :] - (windows * low).sum(-1)


def window_rate(residual: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean |high-pass residual| over a window's centres, (..., W, J) with the (..., W) mask of the centres inside the
    episode -> (..., J): centres before the episode count as zero and the denominator is the whole window W."""
    return (mask[..., None] * residual.abs()).sum(-2) / residual.shape[-2]


def hand_window_rates(residual: torch.Tensor, mask: torch.Tensor, *, net_drive: bool) -> torch.Tensor:
    """Physical joint and feed-forward rates, followed by the D2 net-drive rates when requested.

    Both channels pass identical linear command filters. Average their signed residuals before taking magnitude
    so an ownership transfer between channels has zero net cost.
    """
    if net_drive:
        position, feedforward = residual.split(HAND_JOINTS, dim=-1)
        residual = torch.cat((residual, (position + feedforward) * 0.5), dim=-1)
    return window_rate(residual, mask)


def budget_cost(rate: torch.Tensor, tolerance: float) -> torch.Tensor:
    safe = torch.where(rate > tolerance, rate, torch.full_like(rate, tolerance))
    return (safe / tolerance - 1.0).square()


def drive_requests(mean: torch.Tensor) -> torch.Tensor:
    """The hand's joint-target and feed-forward requests of a mean action, each latent clipped to [-1, 1]."""
    layout = action_layout_of_width(mean.shape[-1])
    return clip_command(mean[..., layout.base_dim:])


def wrist_drive_requests(mean: torch.Tensor) -> torch.Tensor:
    """The base commands as transform_actions bounds them: the floating palm's translation and rotation (two 3-D balls,
    6 columns) or the FR3 arm's seven joint-speed commands (clipped latents)."""
    layout = action_layout_of_width(mean.shape[-1])
    if layout.vector_groups:
        return torch.cat((sqrt_normalize(mean[..., :3]), sqrt_normalize(mean[..., 3:6])), dim=-1)
    return clip_command(mean[..., :layout.base_dim])


def episode_bounds(dones: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    steps = dones.shape[0]
    index = torch.arange(steps, device=dones.device)[:, None].expand_as(dones)
    starts = torch.ones_like(dones)
    starts[1:] = dones[:-1]
    first = torch.where(starts, index, torch.zeros_like(index)).cummax(0).values
    ends = dones.clone()
    ends[-1] = True
    last = torch.where(ends, index, torch.full_like(index, steps - 1)).flip(0).cummin(0).values.flip(0)
    return first, last


@dataclass
class HandCommandSmoothnessLossConfig:

    weight: float = 0.1
    tolerance: float = 0.15
    # The averaging window [s]: a whole number of control steps (20 at 20 Hz, 60 at 60 Hz).
    window_s: float = 1.0
    endpoints_per_minibatch: int = 256
    # The smoothness lanes per rank (core/rl/smoothness_lanes.py), the only data of the loss: noise-free lanes acting
    # with the policy mean. As many as the loss samples endpoint lanes per minibatch (256), independent of the number
    # of environments; a small run (smokes of 64-128 environments) keeps at most one eighth of its environments, at
    # least one.
    lanes: int = 256
    seed: int = 0
    # Off unless a recipe enables it; every run's default recipe does (default_command_smoothness_config).
    wrist_weight: float = 0.0
    wrist_tolerance: float | None = None
    # No assumed wrist bandwidth. An experiment must choose both frequencies explicitly before enabling the term.
    wrist_translation_cutoff_hz: float | None = None
    wrist_rotation_cutoff_hz: float | None = None

    def __post_init__(self) -> None:
        if (isinstance(self.wrist_weight, bool) or not isinstance(self.wrist_weight, (int, float))
                or not math.isfinite(self.wrist_weight) or self.wrist_weight < 0):
            raise ValueError("hand_command_smoothness.wrist_weight must be a nonnegative number")
        for name in ("weight", "tolerance", "wrist_tolerance"):
            value = getattr(self, name)
            if name == "wrist_tolerance" and value is None and self.wrist_weight == 0:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"hand_command_smoothness.{name} must be a positive number")
        for name in ("wrist_translation_cutoff_hz", "wrist_rotation_cutoff_hz"):
            value = getattr(self, name)
            if value is None and self.wrist_weight == 0:
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    or not 0 < value < POLICY_FREQUENCY_HZ / 2):
                raise ValueError(f"hand_command_smoothness.{name} must be explicitly set between 0 and Nyquist")
        if (isinstance(self.window_s, bool) or not isinstance(self.window_s, (int, float))
                or not math.isfinite(self.window_s) or self.window_s <= 0):
            raise ValueError("hand_command_smoothness.window_s must be a positive number of seconds")
        window_steps(self.window_s, POLICY_FREQUENCY_HZ)
        if type(self.endpoints_per_minibatch) is not int or self.endpoints_per_minibatch < 1:
            raise ValueError("hand_command_smoothness.endpoints_per_minibatch must be a positive integer")
        if type(self.lanes) is not int or self.lanes < 1:
            raise ValueError("hand_command_smoothness.lanes must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("hand_command_smoothness.seed must be an integer")


def default_command_smoothness_config() -> dict:
    """Every run: preserve slow wrist motion and gently charge sustained fast reversals.

    The 2026-10-30 recipe keeps unit-amplitude 1 Hz and 0.2-amplitude 2 Hz requests within budget.
    """
    return asdict(HandCommandSmoothnessLossConfig(
        wrist_weight=0.01, wrist_tolerance=0.05,
        wrist_translation_cutoff_hz=3.0, wrist_rotation_cutoff_hz=3.0,
    ))


def hand_mean_highpass_contract(config: HandCommandSmoothnessLossConfig,
                                action_dim: int = FEEDFORWARD_ACTION_DIM, *, command_ema_weight: float) -> dict:
    """The term's identity; ``action_dim`` the actor's action width (the floating palm's or the FR3 arm's layout),
    ``command_ema_weight`` the command filter's weight the scored requests pass (the environment's)."""
    window = window_steps(config.window_s, POLICY_FREQUENCY_HZ)
    filtered = ["hand_position", "hand_feedforward"] + ([] if action_layout_of_width(action_dim).vector_groups
                                                       else ["fr3_arm_joint_speed"])
    contract = {"kind": HAND_MEAN_HIGHPASS_KIND,
            "data": "smoothness_lanes_only_noise_free_actor_mean_actions_their_observations",
            "lanes_per_rank_requested": config.lanes,
            "requests": "drive_increments_clipped_position_and_gain_1_incremental_feedforward",
            "request_unit": "commanded_speed_over_the_velocity_limit",
            "feedforward_mode": "increment",
            "fir": "identity_minus_normalized_hamming_sinc_lowpass",
            "policy_frequency_hz": POLICY_FREQUENCY_HZ, "cutoff_hz": HAND_CUTOFF_HZ, "fir_span_s": FIR_SPAN_S,
            "fir_taps": 2 * fir_half_width(POLICY_FREQUENCY_HZ) + 1,
            "statistic": "mean_abs_highpass_residual_over_window",
            "window_s": float(config.window_s), "window_centres": window, "denominator": window,
            "tolerance": float(config.tolerance),
            "cost": "squared_hinge_of_rate_over_tolerance_minus_one", "weight": float(config.weight),
            "endpoints_per_minibatch": config.endpoints_per_minibatch, "actor_mode": "eval",
            "insertion": "after_zero_grad_before_ppo_backward", "rank_weighting": "valid_endpoint_share",
            "executed_requests": {"filter": "command_ema_torch_lerp", "weight": validate_command_ema_weight(
                                      command_ema_weight), "channels": filtered,
                                  "window_start_state": "recorded_lane_filter_state_before_the_window_first_row_detached",
                                  "rows_before_the_episode": "no_filter_update",
                                  "gradient": "through_the_filter_to_every_request_of_the_window"}}
    if config.wrist_weight > 0 and not action_layout_of_width(action_dim).vector_groups:
        # The FR3 arm: its seven joint-speed commands, one cutoff (the translation one) for all of them.
        contract["wrist"] = {
            "requests": "fr3_arm_seven_joint_speed_commands_clipped",
            "statistic": "mean_abs_highpass_residual_over_window_per_joint",
            "tolerance": float(config.wrist_tolerance), "weight": float(config.wrist_weight),
            "aggregation": "independent_mean_over_seven_joints_added_to_original_hand_loss",
            "cutoff_hz": float(config.wrist_translation_cutoff_hz),
            "policy_frequency_hz": POLICY_FREQUENCY_HZ,
            "fir": "identity_minus_normalized_hamming_sinc_lowpass_same_span",
        }
    elif config.wrist_weight > 0:
        contract["wrist"] = {
            "requests": "translation_and_rotation_increments_separate_3d_sqrt_ball_maps",
            "statistic": "mean_abs_highpass_residual_over_window_per_axis",
            "tolerance": float(config.wrist_tolerance), "weight": float(config.wrist_weight),
            "aggregation": "independent_mean_over_six_axes_added_to_original_hand_loss",
            "translation_cutoff_hz": float(config.wrist_translation_cutoff_hz),
            "rotation_cutoff_hz": float(config.wrist_rotation_cutoff_hz),
            "policy_frequency_hz": POLICY_FREQUENCY_HZ,
            "fir": "identity_minus_normalized_hamming_sinc_lowpass_with_independent_cutoffs_same_span",
        }
    return contract


class HandCommandSmoothnessLoss:
    """The hand mean high-pass on the smoothness lanes ``lane_ids`` (core/rl/smoothness_lanes.py; their environment
    indices): the policy mean's requests along the lanes' noise-free history, which they act with the mean. ``lanes``
    (the rank's SmoothnessLanes) adds their contract. Under SAPG each lane acts with its own block's identity (its
    recorded observations carry the block id), so its endpoints train that block's mean; ``lane_blocks`` (per lane its
    block, of ``blocks``) only labels the per-block cost readouts (``hand_highpass_l1_cost_block<b>``)."""

    def __init__(self, actor, lane_ids: torch.Tensor, configuration: dict, *, command_ema_weight: float, rank: int = 0,
                 world_size: int = 1, lanes=None, action_dim: int = FEEDFORWARD_ACTION_DIM,
                 hand_smoothness_basis: str = "actuator_channels", lane_blocks: torch.Tensor | None = None,
                 blocks: int = 1) -> None:
        self.cfg = HandCommandSmoothnessLossConfig(**configuration)
        # The wrist requests: the floating palm's two 3-D groups (translation, rotation) or the FR3 arm's seven joints.
        self.action_dim = action_dim
        layout = action_layout_of_width(action_dim)
        self.wrist_groups = layout.vector_groups
        # The command filter the scored requests pass (core/control/command_filter.py; the environment's
        # command_ema_weight) and the columns of its recorded state: the hand's joint-target and feed-forward channels,
        # then the FR3 arm's joint-speed channels (the floating palm is unfiltered).
        self.command_ema_weight = validate_command_ema_weight(command_ema_weight)
        self.command_columns = 2 * HAND_JOINTS + (0 if self.wrist_groups else layout.base_dim)
        if hand_smoothness_basis not in ("actuator_channels", "d2_net_drive"):
            raise ValueError(f"Unknown hand smoothness basis {hand_smoothness_basis!r}")
        self.net_drive = hand_smoothness_basis == "d2_net_drive"
        if self.net_drive and getattr(actor, "split_head", None) is None:
            raise ValueError("The d2_net_drive hand smoothness budget requires a D2 split actor")
        self.actor = actor
        # A recurrent actor replays each window from the lanes' own memory before its first observation.
        self.recurrent = bool(actor.is_recurrent)
        self._hidden_states = []
        self.lane_ids = lane_ids
        self.lanes = lanes
        # Each lane's SAPG block (one block without SAPG) and this update's per-block (cost sum, endpoints).
        self.blocks = int(blocks)
        self.lane_blocks = (torch.zeros_like(lane_ids, dtype=torch.long) if lane_blocks is None
                            else lane_blocks.to(device=lane_ids.device, dtype=torch.long))
        self._block_costs = torch.zeros(self.blocks, 2, dtype=torch.float64, device=lane_ids.device)
        self.groups = tuple(actor.obs_groups)
        # The run's control rate: the FIR half width and the window in control steps follow from their seconds.
        self.frequency_hz = POLICY_FREQUENCY_HZ
        self.half_width = fir_half_width(self.frequency_hz)
        self.window = window_steps(self.cfg.window_s, self.frequency_hz)
        # Steps kept across rollouts: a window's centres and the FIR margin on both sides (27 at 20 Hz, 83 at 60 Hz).
        self.history = self.window - 1 + 2 * self.half_width
        self.rank, self.world_size = rank, world_size
        # Each rank's endpoint sample follows from (seed, rank, update): the update count, equal on every rank, is the
        # only sampler state a checkpoint carries (rank zero saves it, every rank restores its own stream).
        self.generator = torch.Generator(device=lane_ids.device)
        self.updates = 0
        self._observations, self._dones = [], []
        # Per recorded step the lanes' command filter state before that step's requests (lanes, command_columns).
        self._command_states = []
        self._carried = 0
        self._span = None
        self._metrics = []
        self._wrist_metrics = []
        self._calls = 0
        # This update's local endpoint count (prepare), reported by finish_update.
        self._endpoints = 0.0

    def contract(self) -> dict:
        contract = {**hand_mean_highpass_contract(self.cfg, self.action_dim, command_ema_weight=self.command_ema_weight),
                    "seed": self.cfg.seed}
        if self.net_drive:
            contract["hand_budget_input"] = "d2_net_drive"
        if self.lanes is not None:
            contract["lanes"] = self.lanes.contract()
        if self.recurrent:
            contract["recurrent"] = {"memory": "smoothness_lane_own_pre_observation_h_c", "tbptt_steps": 16}
        return contract

    # -- rollout -------------------------------------------------------------------------------------------------
    def record_observations(self, obs, hidden_state=None, *, command_state: torch.Tensor) -> None:
        """One step of the lanes: their observation (of every environment), a recurrent actor's memory before it, and
        ``command_state`` (lanes, command_columns): the lanes' command filter state before this step's requests
        (SmoothnessLanes.command_state)."""
        if len(self._observations) != len(self._dones):
            raise RuntimeError("Hand mean high-pass: an observation arrived before the previous step's done flags")
        if self.recurrent != (hidden_state is not None):
            raise RuntimeError("Hand mean high-pass: a recurrent actor records its memory with every observation")
        if tuple(command_state.shape) != (len(self.lane_ids), self.command_columns):
            raise ValueError(f"Hand mean high-pass: the lanes' command filter state must be "
                             f"{(len(self.lane_ids), self.command_columns)}; got {tuple(command_state.shape)}")
        self._observations.append(obs[self.lane_ids].select(*self.groups).detach())
        self._command_states.append(command_state.detach())
        if self.recurrent:
            self._hidden_states.append(tuple(value.detach() for value in hidden_state))

    def record_dones(self, dones: torch.Tensor) -> None:
        if len(self._dones) + 1 != len(self._observations):
            raise RuntimeError("Hand mean high-pass: done flags without a recorded observation")
        self._dones.append(dones[self.lane_ids].reshape(-1).bool().detach())

    # -- update --------------------------------------------------------------------------------------------------
    def prepare(self) -> None:
        if len(self._observations) != len(self._dones):
            raise RuntimeError("Hand mean high-pass: the rollout ended between an observation and its done flags")
        self._span = None
        self.updates += 1
        self.generator.manual_seed((self.cfg.seed + 1) * 2 ** 40 + self.rank * 2 ** 32 + self.updates)
        steps = len(self._observations)
        device = self.lane_ids.device
        centre = lane = None
        if steps > self._carried:
            observations = torch.stack(self._observations)  # (S, N)
            dones = torch.stack(self._dones)
            first, last = episode_bounds(dones)
            index = torch.arange(steps, device=device)[:, None].expand_as(dones)
            half = self.half_width
            valid = (index - half >= first) & (index + half <= last)
            start = max(self._carried - half, half)
            processed = torch.zeros_like(valid)
            processed[start:steps - half] = True
            centre, lane = torch.nonzero(valid & processed, as_tuple=True)
        count = torch.tensor([0.0 if centre is None else float(len(centre))], device=device, dtype=torch.float64)
        total = count.clone()
        if self.world_size > 1:
            # Every rank reaches this collective once per update, with or without endpoints.
            torch.distributed.all_reduce(total, op=torch.distributed.ReduceOp.SUM)
        self._endpoints = float(count)
        if centre is not None:
            rank_weight = float(count * self.world_size / total) if float(total) > 0 else 0.0
            self._span = dict(observations=observations, first=first, centre=centre, lane=lane,
                              rank_weight=rank_weight, command_state=torch.stack(self._command_states))
            if self.recurrent:
                # (steps, lanes, layers, hidden) per h and c.
                self._span["hidden"] = tuple(torch.stack([state[k] for state in self._hidden_states]).transpose(1, 2)
                                             for k in range(2))

    def minibatch_loss(self) -> torch.Tensor | None:
        # Every PPO minibatch counts, with or without endpoints: the multi-GPU mean divides by every rank.
        self._calls += 1
        span = self._span
        if span is None or not len(span["centre"]):
            return None
        window, offsets = self.window, self.half_width
        count = min(self.cfg.endpoints_per_minibatch, len(span["centre"]))
        pick = torch.randperm(len(span["centre"]), generator=self.generator, device=span["centre"].device)[:count]
        endpoint, lane = span["centre"][pick], span["lane"][pick]
        episode_first = span["first"][endpoint, lane]
        # Observations endpoint - window + 1 - H .. endpoint + H; rows before the episode serve only masked centres.
        rows = endpoint[:, None] - (window - 1) - offsets + torch.arange(window + 2 * offsets, device=endpoint.device)
        valid = rows >= episode_first[:, None]
        rows = torch.maximum(rows, episode_first[:, None])
        obs = span["observations"][rows.reshape(-1), lane.repeat_interleave(rows.shape[1])]
        training = self.actor.training
        self.actor.eval()
        try:
            if self.recurrent:
                # From the memory before the window's first (clamped) observation; clamped rows keep the memory.
                hidden = tuple(value[rows[:, 0], lane].transpose(0, 1).contiguous() for value in span["hidden"])
                sequence = obs.reshape(count, rows.shape[1]).transpose(0, 1)
                mean, _ = self.actor.policy_stats_sequence(sequence, hidden, valid.T)
                mean = mean.transpose(0, 1).reshape(-1, mean.shape[-1])
            else:
                mean, _ = self.actor.policy_stats(obs)
        finally:
            self.actor.train(training)
        # A D2 actor turns its deterministic actions into the executed commands through its split (core/rl/model/d2.py).
        split_requests = getattr(self.actor, "drive_requests", None)
        requests = (drive_requests(mean) if split_requests is None else split_requests(mean, obs)
                    ).reshape(count, rows.shape[1], -1)
        wrist_requests = (wrist_drive_requests(mean).reshape(count, rows.shape[1], -1) if self.cfg.wrist_weight > 0
                          else None)
        # The executed requests (core/control/command_filter.py): the window's requests through the action terms'
        # filter, from the lane's recorded filter state before the window's first (clamped) row - at rest at an episode
        # start, the true state for a window that starts mid-episode (carried across rollouts with the observations);
        # the rows before the episode do not advance it. The FR3 arm's wrist requests pass their own channels; the
        # floating palm's are unfiltered.
        # The state's columns: the hand's joint-target then feed-forward channels, then the FR3 arm's.
        state = span["command_state"][rows[:, 0], lane]
        width = requests.shape[-1]
        if wrist_requests is not None and not self.wrist_groups:
            executed = replay_executed_requests(
                torch.cat((requests, wrist_requests), dim=-1),
                torch.cat((state[:, :width], state[:, 2 * HAND_JOINTS:]), dim=-1), valid, self.command_ema_weight)
            requests, wrist_requests = executed[..., :width], executed[..., width:]
        else:
            requests = replay_executed_requests(requests, state[:, :width], valid, self.command_ema_weight)
        residual = highpass(requests, cutoff_hz=HAND_CUTOFF_HZ, frequency_hz=self.frequency_hz,
                            half_width=offsets)  # (count, window, J)
        centres = endpoint[:, None] - (window - 1) + torch.arange(window, device=endpoint.device)
        mask = (centres >= (episode_first + offsets)[:, None]).to(residual)
        rates = hand_window_rates(residual, mask, net_drive=self.net_drive)
        costs = budget_cost(rates, self.cfg.tolerance)
        cost = costs[..., width:] if self.net_drive else costs
        objective = cost.mean()
        with torch.no_grad():
            rate = rates[..., width:] if self.net_drive else rates
            active = rates > self.cfg.tolerance
            scored_active = active[..., width:] if self.net_drive else active
            position, feedforward = slice(0, HAND_JOINTS), slice(HAND_JOINTS, width)
            # Population statistics for the optimized signal and separate telemetry for the two actuator channels.
            self._metrics.append([cost.sum().double(), float(cost.numel()), scored_active.sum().double(),
                                  rate.sum().double(), torch.quantile(rate.flatten().float(), 0.9).double(), None,
                                  costs[:, position].sum().double(), float(costs[:, position].numel()),
                                  active[:, position].sum().double(), costs[:, feedforward].sum().double(),
                                  float(costs[:, feedforward].numel()), active[:, feedforward].sum().double()])
            self._metrics[-1].append((span["rank_weight"] * objective).double())
            endpoint_cost = cost.mean(-1).double()
            self._block_costs.index_add_(0, self.lane_blocks[lane],
                                         torch.stack((endpoint_cost, torch.ones_like(endpoint_cost)), dim=1))
        loss = self.cfg.weight * span["rank_weight"] * objective
        if wrist_requests is not None:
            if wrist_requests.shape[-1] == 6:
                wrist_residual = torch.cat((
                    highpass(wrist_requests[..., :3], cutoff_hz=self.cfg.wrist_translation_cutoff_hz,
                             frequency_hz=self.frequency_hz, half_width=offsets),
                    highpass(wrist_requests[..., 3:], cutoff_hz=self.cfg.wrist_rotation_cutoff_hz,
                             frequency_hz=self.frequency_hz, half_width=offsets),
                ), dim=-1)
            else:
                # The FR3 arm's joint-speed commands: one cutoff for all seven (the translation one).
                wrist_residual = highpass(wrist_requests, cutoff_hz=self.cfg.wrist_translation_cutoff_hz,
                                          frequency_hz=self.frequency_hz, half_width=offsets)
            wrist_rate = window_rate(wrist_residual, mask)
            wrist_cost = budget_cost(wrist_rate, self.cfg.wrist_tolerance)
            loss = loss + self.cfg.wrist_weight * span["rank_weight"] * wrist_cost.mean()
            with torch.no_grad():
                wrist_active = wrist_rate > self.cfg.wrist_tolerance
                self._wrist_metrics.append(torch.stack((
                    wrist_cost.sum(), wrist_cost.new_tensor(wrist_cost.numel()),
                    wrist_active.sum(), wrist_rate.sum(),
                    wrist_cost[:, :3].sum(), wrist_cost[:, 3:].sum(),
                    wrist_active[:, :3].sum(), wrist_active[:, 3:].sum(),
                    span["rank_weight"] * wrist_cost.mean(),
                )).double())
        return loss

    def backward_minibatch(self) -> None:
        loss = self.minibatch_loss()
        if loss is None:
            return
        loss.backward()
        with torch.no_grad():
            # The gradient norm includes the wrist term when it is enabled.
            norms = [param.grad.detach().norm() for param in self.actor.parameters() if param.grad is not None]
            self._metrics[-1][5] = torch.stack(norms).norm().double() if norms else loss.new_zeros((), dtype=torch.float64)

    def finish_update(self) -> dict[str, float]:
        device = self.lane_ids.device
        local = torch.zeros(26 + 2 * self.blocks, dtype=torch.float64, device=device)
        if self._metrics:
            for slot, index in ((0, 0), (1, 1), (2, 2), (3, 3), (9, 6), (10, 7), (11, 8), (12, 9), (13, 10), (14, 11)):
                local[slot] = sum(m[index] for m in self._metrics)
            local[4] = torch.stack([m[4] for m in self._metrics]).mean()
            local[5] = 1.0
            norms = [m[5] for m in self._metrics if m[5] is not None]
            local[6] = torch.stack(norms).mean() if norms else 0.0
            local[15] = sum(m[12] for m in self._metrics)
        local[16] = float(self._calls)
        local[7] = self._endpoints
        local[8] = float(len(self.lane_ids))
        if self._wrist_metrics:
            local[17:26] = torch.stack(self._wrist_metrics).sum(0)
        local[26:] = self._block_costs.flatten()
        if self.world_size > 1:
            torch.distributed.all_reduce(local, op=torch.distributed.ReduceOp.SUM)
        total = local.cpu().tolist()
        elements, ranks = max(total[1], 1.0), max(total[5], 1.0)
        # cost and objective as optimized: the multi-GPU mean of the rank-weighted minibatch means (each rank weights
        # its sample by its share of the valid endpoints); the other entries pool the sampled elements.
        cost = total[15] / max(total[16], 1.0)
        metrics = {"hand_highpass_l1_cost": cost, "hand_highpass_l1_objective": self.cfg.weight * cost,
                   "hand_highpass_l1_active": total[2] / elements, "hand_highpass_l1_r_mean": total[3] / elements,
                   "hand_highpass_l1_r_p90_rankmean": total[4] / ranks,
                   "hand_highpass_l1_grad_norm_rankmean": total[6] / ranks,
                   "hand_highpass_l1_endpoints_per_lane": total[7] / max(total[8], 1.0),
                   "hand_highpass_l1_cost_position": total[9] / max(total[10], 1.0),
                   "hand_highpass_l1_cost_feedforward": total[12] / max(total[13], 1.0),
                   "hand_highpass_l1_active_position": total[11] / max(total[10], 1.0),
                   "hand_highpass_l1_active_feedforward": total[14] / max(total[13], 1.0)}
        # Every block's mean endpoint cost over its lanes' sampled endpoints (pooled over the ranks).
        metrics.update({f"hand_highpass_l1_cost_block{block}": total[26 + 2 * block] / max(total[27 + 2 * block], 1.0)
                        for block in range(self.blocks)})
        wrist_elements = max(total[18], 1.0)
        wrist_group_elements = max(total[18] / 2, 1.0)
        wrist_cost = total[25] / max(total[16], 1.0)
        metrics.update({
            "wrist_highpass_l1_cost": wrist_cost,
            "wrist_highpass_l1_objective": self.cfg.wrist_weight * wrist_cost,
            "wrist_highpass_l1_active": total[19] / wrist_elements,
            "wrist_highpass_l1_r_mean": total[20] / wrist_elements,
        })
        if self.wrist_groups:
            # The floating palm's translation (3 columns) and rotation (3 columns) halves; the FR3 arm's seven joints
            # have one cutoff and no such split.
            metrics.update({
                "wrist_highpass_l1_cost_translation": total[21] / wrist_group_elements,
                "wrist_highpass_l1_cost_rotation": total[22] / wrist_group_elements,
                "wrist_highpass_l1_active_translation": total[23] / wrist_group_elements,
                "wrist_highpass_l1_active_rotation": total[24] / wrist_group_elements,
            })
        self._endpoints = 0.0
        self._calls = 0
        self._block_costs.zero_()
        keep = min(self.history, len(self._observations))
        self._observations, self._dones = self._observations[-keep:], self._dones[-keep:]
        self._hidden_states = self._hidden_states[-keep:]
        self._command_states = self._command_states[-keep:]
        self._carried = keep
        self._span = None
        self._metrics = []
        self._wrist_metrics = []
        return metrics

    def state_dict(self) -> dict:
        return {"config": asdict(self.cfg), "updates": self.updates}

    def load_state_dict(self, state: dict) -> None:
        config = dict(state["config"])
        saved = HandCommandSmoothnessLossConfig(**config)
        if asdict(saved) != asdict(self.cfg):
            raise ValueError("The saved hand mean high-pass differs from the configured one")
        if type(state.get("updates")) is not int or state["updates"] < 0:
            raise ValueError("The saved hand mean high-pass has no valid update count")
        self.updates = state["updates"]


__all__ = [
    "FIR_SPAN_S",
    "HAND_CUTOFF_HZ",
    "HAND_MEAN_HIGHPASS_KIND",
    "METRIC_NAMES",
    "HandCommandSmoothnessLoss",
    "HandCommandSmoothnessLossConfig",
    "budget_cost",
    "drive_requests",
    "default_command_smoothness_config",
    "wrist_drive_requests",
    "episode_bounds",
    "fir_half_width",
    "hand_mean_highpass_contract",
    "highpass",
    "lowpass_taps",
    "whole_control_steps",
    "window_rate",
    "window_steps",
]
