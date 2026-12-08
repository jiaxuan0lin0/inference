"""AdjustOnTable's readable metric names and its console (the in-episode ladder, ladder.py; until 11-25 the per-target
course's tables)."""

from __future__ import annotations

import functools
import io
import math
import re
import statistics
from collections.abc import Mapping, Sequence
from contextlib import redirect_stdout

from rsl_rl.utils.logger import Logger

from manipulation.tasks.functional_grasping.core.rl.metrics_console import _TARGET, _number, _width

from ...core.rl.episode_metrics import (divert_target_metrics, diverts_target_metrics, episode_means,
                                        one_event_per_step, write_scalar_metrics)
from .course.tolerances import COURSE_REFERENCE_POSITION_M, COURSE_REFERENCE_ROTATION_RAD
from .ladder import START_SOURCE_NAMES

_DEGREES = 180.0 / math.pi
_COURSE_REFERENCE = {'Position_cm': 100.0 * COURSE_REFERENCE_POSITION_M,
                     'Rotation_deg': _DEGREES * COURSE_REFERENCE_ROTATION_RAD}
_POSE_FIELDS = {'initial_position_error_m': ('Position_cm/reset', 100.0),
                'position_error_m': ('Position_cm/episode_end', 100.0),
                'wrist_position_error_m': ('WristPosition_cm/episode_end', 100.0),
                'palm6_position_error_m': ('Palm6Position_cm/episode_end', 100.0),
                'initial_rotation_error_rad': ('Rotation_deg/reset', _DEGREES),
                'rotation_error_rad': ('Rotation_deg/episode_end', _DEGREES),
                'hand_rms_error_rad': ('HandRMS_deg/episode_end', _DEGREES),
                'hand_max_error_rad': ('HandMax_deg/episode_end', _DEGREES),
                'node_way_max_m': ('NodeWay_cm/worst_episode_end', 100.0),
                'node_way_mean_m': ('NodeWay_cm/mean_episode_end', 100.0),
                'node_angle_max_rad': ('NodeAngle_deg/worst_episode_end', _DEGREES)}
PROGRESS_TERMS = ("palm_progress", "object_reach_progress", "reference_recall_progress", "finger_progress",
                  "seated_depth_progress", "approach_progress", "contact_hold_progress",
                  "reach_duration_progress", "reference_hold_progress", "height_progress", "kept_progress",
                  "lift_certificate", "table_region_level")
_TARGET_FIELDS = {
    'ladder_start_h0': 'Ladder/start_h0', 'ladder_highest_row': 'Ladder/highest_row',
    'ladder_paid_rows': 'Ladder/paid_rows', 'ladder_final_success': 'Ladder/final_success_rate',
    'ladder_start_source': 'Ladder/start_source', 'ladder_ended_at_zero': 'Ladder/ended_at_zero_rate',
    'success_rate': 'Success/ladder_final_rate', 'final_certificate_success_rate': 'Success/fixed_final_rate',
    'fingertip_contact_rate': 'Contact/fingertip_contact_rate', 'contact_ready_rate': 'Contact/ready_rate',
    'grasp_established_rate': 'Contact/established_rate', 'physical_grasp_stable_rate': 'Contact/stable_rate',
    'thumb_contact_rate': 'Contact/thumb_rate', 'thumb_free_support_rate': 'Contact/support_without_thumb_rate',
    'object_table_contact_force_n': 'Safety/object_table_force_N',
    'object_table_contact_rate': 'Safety/object_table_contact_at_end_rate',
    'out_of_bounds_rate': 'Safety/out_of_bounds_rate', 'episode_steps': 'Episode/steps',
    'target_blend': 'Guidance/height_blend', 'target_full_rate': 'Guidance/full_rate',
    'target_active_rate': 'Guidance/active_rate', 'best_se3_quality': 'Quality/best_se3',
    'best_hand_quality': 'Quality/best_hand',
    # The best-so-far shaping's payments of the episode per reward term (best_progress.TERMS; a test pins the list, so
    # this reader stays free of the simulator imports).
    **{f'{term}_paid': f'Reward/{term}_paid' for term in PROGRESS_TERMS}}
_GLOBAL_FIELDS = {'Metrics/grasp/target_position_error_m': ('AllTargets/Position_cm/episode_end', 100.0),
                  'Metrics/grasp/target_rotation_error_rad': ('AllTargets/Rotation_deg/episode_end', _DEGREES),
                  'Metrics/grasp/target_hand_rms_error_rad': ('AllTargets/HandRMS_deg/episode_end', _DEGREES),
                  'Metrics/grasp/target_hand_max_error_rad': ('AllTargets/HandMax_deg/episode_end', _DEGREES),
                  'Metrics/grasp/target_node_way_max_m': ('AllTargets/NodeWay_cm/worst_episode_end', 100.0),
                  'Metrics/grasp/target_node_angle_max_rad': ('AllTargets/NodeAngle_deg/worst_episode_end', _DEGREES)}


def readable_metrics(raw: Mapping[str, float]) -> dict[str, float]:
    result = {}
    targets: dict[int, dict[str, float]] = {}
    for name, value in raw.items():
        match = _TARGET.match(name)
        if match:
            targets.setdefault(int(match[1]), {})[match[2]] = value
        elif name in _GLOBAL_FIELDS:
            renamed, scale = _GLOBAL_FIELDS[name]
            result[renamed] = value * scale
        else:
            result[name] = value
    for target_id, fields in sorted(targets.items()):
        prefix = f'Targets/{target_id}/'
        for name, value in fields.items():
            if name in _POSE_FIELDS:
                renamed, scale = _POSE_FIELDS[name]
                result[prefix + renamed] = value * scale
            elif name in _TARGET_FIELDS:
                result[prefix + _TARGET_FIELDS[name]] = value
            elif name == 'relative_object_height_m':
                result[prefix + 'Lift/height_cm'] = value * 100.0
            elif name == 'object_clearance_m':
                result[prefix + 'Lift/clearance_cm'] = value * 100.0
            else:
                result[prefix + 'Diagnostics/' + name] = value
    return dict(sorted(result.items(), key=lambda item: _natural_key(item[0])))


@functools.lru_cache(maxsize=None)
def _natural_key(value: str) -> tuple:
    return tuple((int(part) if part.isdigit() else part for part in re.split('(\\d+)', value)))


def has_target_ids(metrics: Mapping[str, float]) -> bool:
    """bool(target_ids(metrics)), stopping at the first per-target name."""
    return any(name.startswith('Targets/') for name in metrics)


def target_ids(metrics: Mapping[str, float]) -> list[int]:
    return sorted({int(name.split('/')[1]) for name in metrics if name.startswith('Targets/')})


def custom_scalar_layout(ids: Sequence[int]) -> dict:
    layout = {}
    for target_id in sorted(ids):
        prefix = f'Targets/{target_id}/'
        panels = {}
        for group, title in (('Position_cm', 'Position error (cm)'), ('Rotation_deg', 'Rotation error (deg)')):
            panels[title] = ['Multiline', [f'^{prefix}{group}/{name}$' for name in ('reset', 'episode_end')]]
        panels['Ladder rows'] = ['Multiline', [f'^{prefix}Ladder/{name}$' for name in ('start_h0', 'highest_row',
                                                                                        'paid_rows')]]
        panels['Final success'] = ['Multiline', [f'^{prefix}Success/ladder_final_rate$',
                                                 f'^{prefix}Success/fixed_final_rate$']]
        layout[f'Target {target_id}'] = panels
    return layout


def _table(rows: list[list[str]]) -> str:
    widths = [max((_width(row[column]) for row in rows)) for column in range(len(rows[0]))]
    rendered = []
    for index, row in enumerate(rows):
        rendered.append(' | '.join((value + ' ' * (width - _width(value)) for value, width in zip(row, widths))))
        if index == 0:
            rendered.append('-+-'.join(('-' * width for width in widths)))
    return '\n'.join(rendered)


def format_target_tables(metrics: Mapping[str, float]) -> str:
    if 'ContinuationPool/updated' in metrics:
        return format_replay_episode_groups(metrics)
    ids = target_ids(metrics)
    if not ids:
        return ''
    rows = [['Target', 'Start h0', 'Confirmed', 'Paid', 'Pos cm', 'Rot deg', 'Node way cm', 'Node angle deg',
             'Final%']]
    for target_id in ids:
        prefix = f'Targets/{target_id}/'
        get = lambda suffix: metrics.get(prefix + suffix)  # noqa: E731
        rows.append([str(target_id), _number(get('Ladder/start_h0')), _number(get('Ladder/highest_row')),
                     _number(get('Ladder/paid_rows')), _number(get('Position_cm/episode_end')),
                     _number(get('Rotation_deg/episode_end')), _number(get('NodeWay_cm/worst_episode_end')),
                     _number(get('NodeAngle_deg/worst_episode_end')),
                     _number(get('Ladder/final_success_rate'), percent=True)])
    return _table(rows)


def format_replay_episode_groups(metrics: Mapping[str, float]) -> str:
    """The pool's episode groups (continuation_pool.sampling.EpisodeGroups: per target, start h0 and source)."""
    groups = {}
    for key in metrics:
        if key.startswith('ContinuationPool/') and key.endswith('/episodes'):
            prefix = key.rsplit('/', 1)[0]
            _, target, _, source = prefix.split('/')
            groups.setdefault(int(target), {}).setdefault(source, []).append(prefix)
    if not groups:
        # Above the per-target limit the console's view holds the episode groups' sums only (episode_metrics.console_view).
        hidden = [value for key, value in metrics.items()
                  if key.startswith('Console/sum/ContinuationPool/') and key.endswith('/episodes')]
        if hidden:
            return f'Completed episodes this rollout: {sum(hidden):.0f} (per target: the target_metrics files)'
        return 'Completed episodes this rollout: 0 (no new error/success statistics)'

    def total(prefixes, name):
        return sum((metrics[p + '/' + name] for p in prefixes))

    def weighted(prefixes, name):
        return sum((metrics[p + '/' + name] * metrics[p + '/episodes'] for p in prefixes))

    rows = [['Target', 'Source', 'N', 'Start h0', 'Highest row', 'Pos cm', 'Rot deg', 'Node way cm', 'Node angle deg',
             'Final%']]
    for target in sorted(groups):
        for source in ('original', 'pool'):
            prefixes = groups[target].get(source, [])
            count = total(prefixes, 'episodes')
            if not count:
                continue
            start = sum(int(p.split('/')[2]) * metrics[p + '/episodes'] for p in prefixes) / count
            cells = [f'{weighted(prefixes, name) / count * scale:.2f}'
                     for name, scale in (('pos', 100), ('rot', _DEGREES), ('node_way', 100), ('node_angle', _DEGREES))]
            rows.append([str(target), source, str(int(count)), f'{start:.2f}',
                         f'{weighted(prefixes, "highest_row") / count:.2f}', *cells,
                         f'{100 * total(prefixes, "successes") / count:.1f}%'])
    return _table(rows)


def _progress_credit(metrics: Mapping[str, float]) -> bool:
    return any((name.endswith('/Reward/palm_progress_paid') or name.endswith('/Reward/finger_progress_paid')
                for name in metrics))


def format_target_progress(metrics: Mapping[str, float]) -> str:
    if 'ContinuationPool/updated' in metrics:
        return ''
    credit = _progress_credit(metrics)
    rows = [['Target', 'dPos ref cm', 'dRot ref deg', 'Palm paid', 'Finger paid']]
    for target_id in target_ids(metrics):
        prefix = f'Targets/{target_id}/'
        deltas = []
        for group in ('Position_cm', 'Rotation_deg'):
            # The constant reference error in the group's unit (tolerances.COURSE_REFERENCE_*).
            end = metrics.get(prefix + group + '/episode_end')
            value = None if end is None else _COURSE_REFERENCE[group] - end
            deltas.append('--' if value is None else f'{value:+.2f}' if math.isfinite(value) else _number(value))
        rows.append([str(target_id), *deltas, _gain(metrics.get(prefix + 'Reward/palm_progress_paid')),
                     _gain(metrics.get(prefix + 'Reward/finger_progress_paid'))])
    return _table(rows) if len(rows) > 1 and credit else ''


def _gain(value: float | None) -> str:
    return f'{value:.4f}' if value is not None and math.isfinite(value) else _number(value)


def format_ladder(metrics: Mapping[str, float]) -> str:
    """The ladder's summaries (ladder.LadderEpisodeLog): per row (the labels the log wrote, "01_0" ... "13_12") the
    confirmed / paid share and the mean first-payment time, then per start source its share, confirmed rows and final
    success, and the milestones shared by both arms."""
    if 'Ladder/highest_row' not in metrics:
        return ''
    labels = sorted({key[len('Ladder/row_'):-len('/reached_rate')] for key in metrics
                     if key.startswith('Ladder/row_') and key.endswith('/reached_rate')})
    rows = [['Row', *(label.split('_', 1)[1] for label in labels)]]
    for title, name, percent in (('Confirmed', 'reached_rate', True), ('Paid', 'paid_rate', True),
                                 ('First paid s', 'first_paid_s', False)):
        rows.append([title, *(_number(metrics.get(f'Ladder/row_{label}/{name}'), percent=percent) for label in labels)])
    head = (f"Start h0 {_number(metrics.get('Ladder/start_h0'))} | confirmed {_number(metrics.get('Ladder/highest_row'))}"
            f" | paid {_number(metrics.get('Ladder/paid_rows'))} | final "
            f"{_number(metrics.get('Ladder/final_success_rate'), percent=True)} | at row 0 "
            f"{_number(metrics.get('Ladder/ended_at_zero_rate'), percent=True)}")
    sources = ' | '.join(
        f"{name} {_number(metrics.get(f'Ladder/{name}/episode_share'), percent=True)} (confirmed "
        f"{_number(metrics.get(f'Ladder/{name}/highest_row'))}, final "
        f"{_number(metrics.get(f'Ladder/{name}/final_success_rate'), percent=True)})" for name in START_SOURCE_NAMES)
    milestones = ' | '.join(f"{name} {_number(metrics.get(f'Ladder/milestone/{name}_rate'), percent=True)}"
                            for name in ('contact_entry', 'reach', 'final_hold', 'lift', 'final'))
    return head + '\n' + sources + '\n' + milestones + '\n' + _table(rows)


def format_global_grasp(metrics: Mapping[str, float]) -> str:
    fields = (('Contact', 'Metrics/contact_ready_rate', True, 1.0),
              ('Established', 'Metrics/grasp_established_rate', True, 1.0),
              ('Hold latch', 'Metrics/grasp_stable_rate', True, 1.0),
              ('Final hold', 'Metrics/grasp/final_certificate_success_rate', True, 1.0),
              ('Obj-table N', 'Metrics/object_table_contact_force_n', False, 1.0),
              ('Obj-table end', 'Metrics/object_table_contact_rate', True, 1.0))
    if not any((key in metrics for _, key, _, _ in fields)):
        return ''
    values = [_number(metrics[key] * scale if key in metrics else None, percent=percent)
              for _, key, percent, scale in fields]
    return _table([[label for label, _, _, _ in fields], values])


def format_console_details(metrics: Mapping[str, float]) -> str:
    sections = []
    for title, formatter in (
            ('Ladder (ended episodes; paid = paid by the row'"'"'s own hold, latch or window)', format_ladder),
            ('Errors by target (episode means; counts across all ranks)' if 'ContinuationPool/updated' in metrics
             else 'Errors to the final goal by target (episode means)', format_target_tables),
            ('Target progress (+delta = reference error - end error; discounted credits are episode totals)',
             format_target_progress),
            ('Tabletop adjustment (all targets)', format_global_grasp)):
        content = formatter(metrics)
        if content:
            sections.append(title + '\n' + content)
    return '\n\n'.join(sections)


def console_metrics(logger, loss_dict) -> dict[str, float]:
    """The scalars of one log call: the episode means (readable names) and the replay table's ContinuationPool/*
    entries of ``loss_dict``."""
    metrics = readable_metrics(episode_means(logger))
    if 'ContinuationPool/updated' in loss_dict:
        metrics.update({key: value for key, value in loss_dict.items() if key.startswith('ContinuationPool/')})
    return metrics


def log_console(logger, it, start_it, total_it, collect_time, learn_time, loss_dict, learning_rate, action_std,
                rnd_weight, print_minimal=False, width=80, pad=40) -> None:
    metrics = console_metrics(logger, loss_dict)
    from .out_of_bounds import console_line

    out_of_bounds = console_line(metrics)
    write_scalar_metrics(logger, metrics, it)
    # The upstream writer receives the loss entries without the per-target ones of a run above the per-target limit
    # (the same entries otherwise); the console below reads the full loss_dict.
    tensorboard_loss = divert_target_metrics(logger, loss_dict, loss=True)
    # The console reads the per-target tables (continuation pool) as scalars, in this writer process; above the
    # per-target limit it prints aggregates only, as TensorBoard (per-target: target_metrics files), the tables reduced
    # to their families' sums from their columns (console_tables).
    from ...core.rl.episode_metrics import console_tables, console_view
    metrics, loss_dict = (console_tables(logger, metrics), console_tables(logger, loss_dict))
    view, loss_dict = (console_view(logger, metrics), console_view(logger, loss_dict))
    logger.ep_extras = []
    if not logger._target_layout_written:
        ids = logger.target_ids
        # The layout charts per-target tags, which a run above the per-target limit keeps out of TensorBoard.
        if ids and hasattr(logger.writer, 'add_custom_scalars') and (logger.logger_type == 'tensorboard') \
                and not diverts_target_metrics(logger):
            logger.writer.add_custom_scalars(custom_scalar_layout(ids))
            logger._target_layout_written = True
    tables = format_console_details(view)
    if not has_target_ids(metrics):
        with one_event_per_step(logger):
            Logger.log(logger, it=it, start_it=start_it, total_it=total_it, collect_time=collect_time,
                       learn_time=learn_time, loss_dict=tensorboard_loss, learning_rate=learning_rate,
                       action_std=action_std, rnd_weight=rnd_weight, print_minimal=print_minimal, width=width, pad=pad)
        return
    captured = io.StringIO()
    try:
        with redirect_stdout(captured), one_event_per_step(logger):
            Logger.log(logger, it=it, start_it=start_it, total_it=total_it, collect_time=collect_time,
                       learn_time=learn_time, loss_dict=tensorboard_loss, learning_rate=learning_rate,
                       action_std=action_std, rnd_weight=rnd_weight, print_minimal=True, width=width, pad=pad)
    except Exception:
        print(captured.getvalue(), end='', flush=True)
        raise
    reward = f'{statistics.mean(logger.rewbuffer):.2f}' if logger.rewbuffer else '--'
    print(f'\nPPO {it}/{total_it} | Mean return {reward} | Iteration {collect_time + learn_time:.2f}s', flush=True)
    if 'continuation_pool_pool_states' in loss_dict:
        targets = [t for t in (logger.target_ids or ()) if f'continuation_pool_pool/{t}/states' in loss_dict]
        cells, offered = ([], [])
        for target in targets:
            prefix = f'continuation_pool_pool/{target}/'
            cells.append(f"{target}: {loss_dict[prefix + 'states']:.0f} states, band mean/best "
                         f"{loss_dict[prefix + 'mean_band']:.2f}/{loss_dict[prefix + 'best_band']:.0f}, age "
                         f"{loss_dict[prefix + 'mean_age']:.0f}")
            counts = [loss_dict.get(f'continuation_pool_yield/{target}/original/{name}', 0)
                      for name in ('milestone_candidates', 'candidates', 'admitted')]
            offered.append(f'{target}: {counts[0]:.0f}/{counts[1]:.0f}/{counts[2]:.0f}')
        print(f"Replay pool | steps original/pool {100 * loss_dict['continuation_pool_source_original']:.0f}%/"
              f"{100 * loss_dict['continuation_pool_source_pool']:.0f}% | " + ' | '.join(cells), flush=True)
        if offered:
            print('Pool candidates milestone/all/admitted | ' + ' | '.join(offered), flush=True)
    if 'actual_pose_std_latent' in loss_dict:
        print(f"Policy std (latent) | pose/hand {loss_dict['actual_pose_std_latent']:.4f}/"
              f"{loss_dict['actual_hand_std_latent']:.4f}", flush=True)
    if out_of_bounds is not None:
        print(out_of_bounds, flush=True)
    if tables and (not print_minimal):
        print(tables, flush=True)
