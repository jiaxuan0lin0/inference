"""Pose-search console formatting and per-target metric reductions."""

from __future__ import annotations
from manipulation.tasks.functional_grasping.core.rl.metrics_console import _TARGET, _number, _width
import math
from collections.abc import Mapping, Sequence
_PLACE_ENDINGS = (('success', 'success'), ('search_time_out', 'time-out'), ('hand_object_overload', 'hand/object overload'), ('hand_table_overload', 'hand/table collision'), ('contact_lost', 'two-finger lost'), ('object_out_of_bounds', 'out of bounds'), ('verification_failed', 'hold rejected'))
_PLACE_TASK_REWARDS = (('search_potential', 'potential'), ('certificate_hold_record', 'hold record'), ('success', 'success'), ('closeness_bonus', 'closeness'), ('search_time_out', 'time-out'), ('failure', 'failure'), ('verification_failed', 'hold rejected'))
_PLACE_HAND_COSTS = (('hand_joint_load_cost', 'joint load'), ('hand_command_over_limit_cost', 'over limit'), ('feedforward_fight_cost', 'FF fight'), ('table_contact_cost', 'table contact'))
PLACE_CONSOLE_LEGEND = "q = q_FC / its floor, clipped to [-1, 2] (>= 1 force closure, -1 none); h = the hand's lowest point above the object's lowest point (>= 0 rest-compatible)\nOnly closure/rest = time short of only that certificate condition; Hold best = longest certificate hold / 0.2 s; S2 lost = the two-finger rule's failure; Gaps = shorter S2 gaps per episode; kappa, Load (largest hand joint load / effort limit) and Force (accepted normal force) at the successes"
PLACE_TRANSFER_LEGEND = "Clear fingers = fingers (of 5) whose lowest point is at or above the rest plane; Clear contacts = those of them among the qualified S2 fingers; mean = per control step, max = the mean over the episodes of each one's largest; Part psi = the unweighted mean of the six parts' psi (not the blended height term)"

def _clock(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds):
        return '--'
    total = int(round(seconds))
    return f'{total // 3600}:{total % 3600 // 60:02d}:{total % 60:02d}'

def _scaled(value: float | None, scale: float) -> float | None:
    return None if value is None else value * scale

def _pair(first: float | None, second: float | None, spec: str) -> str:
    if first is None and second is None:
        return '--'

    def cell(value):
        return _number(value) if value is None or not math.isfinite(value) else format(value, spec)
    return f'{cell(first)}/{cell(second)}'

def _aligned_table(rows: list[list[str]]) -> str:
    """The first column left-aligned, the numbers right-aligned."""
    widths = [max((_width(row[column]) for row in rows)) for column in range(len(rows[0]))]
    rendered = []
    for index, row in enumerate(rows):
        cells = [value + ' ' * (width - _width(value)) if column == 0 else ' ' * (width - _width(value)) + value for column, (value, width) in enumerate(zip(row, widths))]
        rendered.append(' | '.join(cells))
        if index == 0:
            rendered.append('-+-'.join(('-' * width for width in widths)))
    return '\n'.join(rendered)

def _named_values(metrics: Mapping[str, float], prefix: str, names: Sequence[tuple[str, str]], *, percent: bool=False, precision: int=2, rest: bool=True) -> list[str]:
    """``label value`` for the known names in order, then (``rest``) any other ``prefix`` metric by its own name."""
    known = {name for name, _ in names}
    cells = [f'{label} {_number(metrics[prefix + name], percent=percent, precision=precision)}' for name, label in names if prefix + name in metrics]
    if rest:
        cells += [f'{key[len(prefix):]} {_number(value, percent=percent, precision=precision)}' for key, value in metrics.items() if key.startswith(prefix) and key[len(prefix):] not in known]
    return cells

def format_place_targets(metrics: Mapping[str, float], *, tick_s: float, step_s: float) -> str:
    """One row per target of the episodes that ended in the iteration (per-target means; the success-time values are
    the pooled ``x rate`` means over the success rate)."""
    targets: dict[int, dict[str, float]] = {}
    for name, value in metrics.items():
        match = _TARGET.match(name)
        if match:
            targets.setdefault(int(match[1]), {})[match[2]] = value
    if not targets:
        return ''
    verify = any(('verification_entered_rate' in values for values in targets.values()))
    rows = [['Target', 'Success', 'Closure', 'q best/end', 'h best/end mm', 'Only closure/rest s', 'Hold best', 'Fingers', 'S2 lost', 'Gaps', 'Episode s', 'kappa', 'Load', 'Force N'] + (['Cand', 'Hold lost'] if verify else [])]
    for target_id in sorted(targets):
        get = targets[target_id].get
        rate = get('certificate_rate')

        def at_success(name: str, percent: bool=False) -> str:
            value = get(name)
            if value is None or rate is None or (not rate > 0.0):
                return '--'
            return _number(value / rate, percent=percent)
        rows.append([str(target_id), _number(rate, percent=True), _number(get('closure_reached_rate'), percent=True), _pair(get('max_closure_margin'), get('final_closure_margin'), '+.2f'), _pair(_scaled(get('max_rest_clearance_m'), 1000.0), _scaled(get('final_rest_clearance_m'), 1000.0), '+.1f'), _pair(_scaled(get('near_missing_force_closure_ticks'), tick_s), _scaled(get('near_missing_rest_clearance_ticks'), tick_s), '.2f'), _number(get('certificate_hold_record'), percent=True), _number(get('final_contact_fingers'), precision=1), _number(get('contact_lost_rate'), percent=True), _number(get('short_possession_losses'), precision=1), _number(_scaled(get('episode_steps'), step_s), precision=1), at_success('closeness_x_rate'), at_success('success_joint_load_x_rate', percent=True), at_success('success_normal_force_n_x_rate')] + ([_number(get('verification_entered_rate'), percent=True), _hold_lost(get)] if verify else []))
    return _aligned_table(rows)

def _hold_lost(get) -> str:
    """The share of a target's provisional candidates whose verification hold was lost (failed or rejected)."""
    entered, failed, rejected = (get('verification_entered_rate'), get('verification_ended_by_failure_rate'), get('verification_failed_rate'))
    if entered is None or failed is None or rejected is None or (not entered > 0.0):
        return '--'
    return _number((failed + rejected) / entered, percent=True)

def format_place_transfer(metrics: Mapping[str, float]) -> str:
    """One row per target of the transfer diagnostics (gpt-6-astra round 16: fingers clearing the rest plane, then
    contacts above it), or "" before they were logged."""
    targets: dict[int, dict[str, float]] = {}
    for name, value in metrics.items():
        match = _TARGET.match(name)
        if match:
            targets.setdefault(int(match[1]), {})[match[2]] = value
    targets = {target: values for target, values in targets.items() if 'clear_fingers_mean' in values}
    if not targets:
        return ''
    rows = [['Target', 'Clear fingers mean/max', 'Clear contacts mean/max', 'Part psi', 'h best mm']]
    for target_id in sorted(targets):
        get = targets[target_id].get
        rows.append([str(target_id), _pair(get('clear_fingers_mean'), get('clear_fingers_max'), '.2f'), _pair(get('clear_contacts_mean'), get('clear_contacts_max'), '.2f'), _number(get('part_potential_mean'), precision=3), _number(_scaled(get('max_rest_clearance_m'), 1000.0), precision=1)])
    return _aligned_table(rows)

def format_place_console(metrics: Mapping[str, float], losses: Mapping[str, float], *, run: Mapping) -> str:
    """The place search's block for one iteration. ``run``: name, it, total_it, iteration_s, collect_s, learn_s,
    elapsed_s, eta_s, steps_per_s, mean_return, mean_length_steps, action_std, learning_rate (None when unknown),
    tick_s (physics) and step_s (control)."""
    step_s = run['step_s']
    lines = ['#' * 120, ' | '.join([f'{run.get('name') or 'run'}', f'iteration {run['it']}/{run['total_it']}', f'{run['iteration_s']:.1f} s (collect {run['collect_s']:.1f} + learn {run['learn_s']:.1f})', f'elapsed {_clock(run.get('elapsed_s'))}', f'ETA {_clock(run.get('eta_s'))}', f'{_number(run.get('steps_per_s'), precision=0)} steps/s'])]
    ppo = [f'return {_number(run.get('mean_return'))}', f'episode {_number(_scaled(run.get('mean_length_steps'), step_s), precision=1)} s', f'action std {_number(run.get('action_std'))}']
    if 'actual_pose_std_latent' in losses and 'actual_hand_std_latent' in losses:
        ppo.append(f'pose/hand std {losses['actual_pose_std_latent']:.3f}/{losses['actual_hand_std_latent']:.3f}')
    if 'kl' in losses:
        ppo.append(f'KL {losses['kl']:.4f} (max {_number(losses.get('kl_max'), precision=4)}, target {_number(losses.get('desired_kl'), precision=4)})')
    if run.get('learning_rate') is not None:
        ppo.append(f'lr {run['learning_rate']:.2e}')
    for name, label in (('value', 'value loss'), ('surrogate', 'surrogate'), ('entropy', 'entropy')):
        if name in losses:
            ppo.append(f'{label} {losses[name]:.4f}')
    lines.append('PPO        | ' + ' | '.join(ppo))
    endings = _named_values(metrics, 'Episode_Termination/', _PLACE_ENDINGS, percent=True)
    lines.append('Endings    | ' + ' | '.join(endings) + '   (last episode of each environment)')
    lines.append('Rewards    | ' + ' | '.join(_named_values(metrics, 'Episode_Reward/', _PLACE_TASK_REWARDS, precision=3, rest=False)))
    task_terms = {'Episode_Reward/' + name for name, _ in _PLACE_TASK_REWARDS}
    others = {key: value for key, value in metrics.items() if key.startswith('Episode_Reward/') and key not in task_terms}
    lines.append('Hand costs | ' + ' | '.join(_named_values(others, 'Episode_Reward/', _PLACE_HAND_COSTS, precision=3)))
    hand = [f'{label} {_number(metrics[key], percent=True)}' for key, label in (('Metrics/hand_command_over_limit/torque_share', 'ticks over the torque limit'), ('Metrics/hand_command_over_limit/range_share', 'over the joint range')) if key in metrics]
    if 'Metrics/object_peak_force_N' in metrics:
        hand.append(f'object peak force {metrics['Metrics/object_peak_force_N']:.1f} N')
    if hand:
        lines.append('Hand       | ' + ' | '.join(hand))
    table = format_place_targets(metrics, tick_s=run['tick_s'], step_s=step_s)
    if table:
        lines += ['', 'Per target (episodes that ended in this iteration)', table, PLACE_CONSOLE_LEGEND]
    transfer = format_place_transfer(metrics)
    if transfer:
        lines += ['', 'Transfer (fingers clearing the rest plane, then contacts above it)', transfer, PLACE_TRANSFER_LEGEND]
    return '\n'.join(lines)
import io
import statistics
from contextlib import redirect_stdout
import torch
from rsl_rl.utils.logger import Logger
from ...core.rl.episode_metrics import divert_target_metrics, episode_means, expand_tables, write_scalar_metrics

def log_console(logger, it, start_it, total_it, collect_time, learn_time, loss_dict, learning_rate, action_std, rnd_weight, width, pad, print_minimal=False) -> None:
    """The place search: the writer receives every metric under its original name (upstream's log, its console
        report discarded); the console prints training_metrics.format_place_console's block."""
    metrics = expand_tables(episode_means(logger))
    # Upstream Logger loops over individual metrics, uploads each scalar and
    # immediately reads it back. Write already-reduced host scalars directly.
    write_scalar_metrics(logger, metrics, it)
    logger.ep_extras = []
    captured = io.StringIO()
    try:
        with redirect_stdout(captured):
            # Without the per-target loss entries of a run above the per-target limit (the same entries otherwise).
            Logger.log(logger, it=it, start_it=start_it, total_it=total_it, collect_time=collect_time, learn_time=learn_time, loss_dict=divert_target_metrics(logger, loss_dict, loss=True), learning_rate=learning_rate, action_std=action_std, rnd_weight=rnd_weight, print_minimal=True, width=width, pad=pad)
    except Exception:
        print(captured.getvalue(), end='', flush=True)
        raise
    iteration_s = collect_time + learn_time
    done = it + 1 - start_it
    collection_size = logger.cfg['num_steps_per_env'] * logger.num_envs * logger.gpu_world_size
    run = {'name': logger.cfg.get('run_name'), 'it': it, 'total_it': total_it, 'iteration_s': iteration_s, 'collect_s': collect_time, 'learn_s': learn_time, 'elapsed_s': logger.tot_time, 'eta_s': logger.tot_time / done * (total_it - start_it - done) if done > 0 else None, 'steps_per_s': collection_size / iteration_s if iteration_s > 0 else None, 'mean_return': statistics.mean(logger.rewbuffer) if logger.rewbuffer else None, 'mean_length_steps': statistics.mean(logger.lenbuffer) if logger.lenbuffer else None, 'action_std': float(torch.as_tensor(action_std).mean()), 'learning_rate': learning_rate, 'tick_s': logger.place_tick_s, 'step_s': logger.place_step_s}
    print(format_place_console(metrics, loss_dict, run=run), flush=True)
