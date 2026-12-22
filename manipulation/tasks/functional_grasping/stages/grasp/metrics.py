from __future__ import annotations
from manipulation.tasks.functional_grasping.core.rl.metrics_console import _TARGET
from manipulation.tasks.functional_grasping.core.rl.metrics_console import _number
from manipulation.tasks.functional_grasping.core.rl.metrics_console import _width
import math
import re
from collections.abc import Mapping, Sequence
_CURRICULUM_TARGET = re.compile('^Curriculum/course/target_(\\d+)/progress_tick$')
_DEGREES = 180.0 / math.pi
_GATE_TICKS = 9 * 1024
_POSE_FIELDS = {'initial_position_error_m': ('Position_cm/reset', 100.0), 'reference_position_error_m': ('Position_cm/contact_reference', 100.0), 'position_error_m': ('Position_cm/episode_end', 100.0), 'position_epsilon_m': ('Position_cm/success_limit', 100.0), 'initial_rotation_error_rad': ('Rotation_deg/reset', _DEGREES), 'reference_rotation_error_rad': ('Rotation_deg/contact_reference', _DEGREES), 'rotation_error_rad': ('Rotation_deg/episode_end', _DEGREES), 'rotation_epsilon_rad': ('Rotation_deg/success_limit', _DEGREES), 'hand_rms_error_rad': ('HandRMS_deg/episode_end', _DEGREES), 'hand_max_error_rad': ('HandMax_deg/episode_end', _DEGREES), 'hand_reference_rms_rad': ('HandRMS_deg/entry_reference', _DEGREES)}
_TARGET_FIELDS = {'curriculum_stage': 'Curriculum/stage', 'curriculum_lambda': 'Curriculum/level', 'success_rate': 'Success/course_rate', 'final_certificate_success_rate': 'Success/final_rate', 'hand_success_required': 'HandRMS_deg/gate_active_fraction', 'hand_joint_uniform_limit': 'HandMax_deg/common_limit_fraction', 'hand_reference_ready': 'Hand/reference_ready_rate', 'hand_reference_pending': 'Hand/reference_pending_rate', 'fingertip_contact_rate': 'Contact/fingertip_contact_rate', 'contact_ready_rate': 'Contact/ready_rate', 'grasp_established_rate': 'Contact/established_rate', 'physical_grasp_stable_rate': 'Contact/stable_rate', 'thumb_contact_rate': 'Contact/thumb_rate', 'thumb_free_support_rate': 'Contact/support_without_thumb_rate', 'prelift_reached_rate': 'Lift/prelift_rate', 'best_prelift_hold_fraction': 'Lift/best_prelift_hold_fraction', 'prelift_height_credit': 'Reward/prelift_height_credit', 'prelift_hold_credit': 'Reward/prelift_hold_credit', 'prelift_completion_credit': 'Reward/prelift_completion_credit', 'object_table_contact_force_n': 'Safety/object_table_force_N', 'object_table_contact_rate': 'Safety/object_table_contact_at_end_rate', 'airborne_ready_rate': 'Lift/airborne_at_end_rate', 'object_table_contact_after_prelift_time_s': 'Safety/object_table_contact_after_prelift_s', 'airborne_time_s': 'Lift/airborne_after_prelift_s', 'post_lift_time_s': 'Lift/after_prelift_s', 'postcert_object_table_contact_rate': 'Diagnostics/post_lift_object_table_contact_rate', 'postcert_hand_table_contact_rate': 'Diagnostics/post_lift_hand_table_contact_rate', 'drop_rate': 'Safety/drop_rate', 'out_of_bounds_rate': 'Safety/out_of_bounds_rate', 'drop_and_out_of_bounds_rate': 'Safety/drop_and_out_of_bounds_rate', 'episode_steps': 'Episode/steps', 'target_blend': 'Guidance/height_blend', 'target_full_rate': 'Guidance/full_rate', 'target_active_rate': 'Guidance/active_rate', 'se3_progress_gain': 'Reward/se3_progress_gain', 'hand_progress_gain': 'Reward/hand_progress_gain', 'post_lift_table_return_cost_integral': 'Reward/post_lift_table_return_cost_integral', 'hand_cost_integral': 'Reward/hand_cost_integral', 'pose_potential_credit': 'Reward/pose_potential_credit', 'hand_progress_credit': 'Reward/hand_progress_credit', 'best_se3_quality': 'Quality/best_se3', 'best_hand_quality': 'Quality/best_hand', 'best_lift_quality': 'Quality/best_lift'}
_GLOBAL_FIELDS = {'Metrics/grasp/target_position_error_m': ('AllTargets/Position_cm/episode_end', 100.0), 'Metrics/grasp/target_rotation_error_rad': ('AllTargets/Rotation_deg/episode_end', _DEGREES), 'Metrics/grasp/target_hand_rms_error_rad': ('AllTargets/HandRMS_deg/episode_end', _DEGREES), 'Metrics/grasp/target_hand_max_error_rad': ('AllTargets/HandMax_deg/episode_end', _DEGREES)}
_REDUNDANT_GLOBAL_BANDS = {'Metrics/grasp/course_level', 'Metrics/grasp/position_tolerance_m', 'Metrics/grasp/rotation_tolerance_rad', 'Metrics/grasp/hand_rms_tolerance_rad'}

def readable_metrics(raw: Mapping[str, float]) -> dict[str, float]:
    result = {}
    targets: dict[int, dict[str, float]] = {}
    for name, value in raw.items():
        if name in _REDUNDANT_GLOBAL_BANDS:
            continue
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
            elif name not in ('hand_rms_epsilon_rad', 'final_hand_rms_epsilon_rad', 'hand_max_epsilon_rad'):
                result[prefix + 'Diagnostics/' + name] = value
        if 'curriculum_lambda' in fields:
            result[prefix + 'Curriculum/stage'] = 1.0 + 9.0 * fields['curriculum_lambda']
        gate = fields.get('hand_success_required')
        stage = fields.get('curriculum_stage')
        if gate is None and stage is not None:
            gate = 1.0 if stage >= 10.0 else 0.0 if stage <= 9.0 else None
        if gate is not None:
            result[prefix + 'HandRMS_deg/gate_active_fraction'] = gate
        if gate is not None and gate > 0.0:
            limit = fields.get('hand_rms_epsilon_rad')
            if limit is None and gate == 1.0:
                limit = fields.get('final_hand_rms_epsilon_rad')
            if limit is not None:
                result[prefix + 'HandRMS_deg/success_limit'] = limit * _DEGREES
            if fields.get('hand_joint_uniform_limit') == 1.0 and 'hand_max_epsilon_rad' in fields:
                result[prefix + 'HandMax_deg/success_limit'] = fields['hand_max_epsilon_rad'] * _DEGREES
    return dict(sorted(result.items(), key=lambda item: _natural_key(item[0])))

def _natural_key(value: str) -> tuple:
    return tuple((int(part) if part.isdigit() else part for part in re.split('(\\d+)', value)))

def target_ids(metrics: Mapping[str, float]) -> list[int]:
    ids = {int(name.split('/')[1]) for name in metrics if name.startswith('Targets/')}
    if 'ContinuationPool/updated' in metrics:
        ids.update((int(name.split('/')[2].removeprefix('target_')) for name in metrics if name.startswith('Curriculum/course/target_')))
    return sorted(ids)

def custom_scalar_layout(ids: Sequence[int]) -> dict:
    layout = {}
    for target_id in sorted(ids):
        prefix = f'Targets/{target_id}/'
        panels = {}
        for group, title in (('Position_cm', 'Position error (cm)'), ('Rotation_deg', 'Rotation error (deg)')):
            panels[title] = ['Multiline', [f'^{prefix}{group}/{name}$' for name in ('reset', 'contact_reference', 'episode_end', 'success_limit')]]
        panels['Hand RMS (deg; limit only when active)'] = ['Multiline', [f'^{prefix}HandRMS_deg/episode_end$', f'^{prefix}HandRMS_deg/success_limit$']]
        panels['Hand maximum (deg; common limit only when active)'] = ['Multiline', [f'^{prefix}HandMax_deg/episode_end$', f'^{prefix}HandMax_deg/success_limit$']]
        panels['Course / final success'] = ['Multiline', [f'^{prefix}Success/course_rate$', f'^{prefix}Success/final_rate$']]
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
    rows = [['Target', 'Stage now', 'Pos cm', 'Rot deg', 'Hand RMS deg', 'Hand max deg', 'Course%', 'Final%']]
    for target_id in ids:
        prefix = f'Targets/{target_id}/'
        get = lambda suffix: metrics.get(prefix + suffix)
        cells = []
        for group in ('Position_cm', 'Rotation_deg', 'HandRMS_deg', 'HandMax_deg'):
            end, limit = (_number(get(f'{group}/episode_end')), _number(get(f'{group}/success_limit')))
            if group in ('HandRMS_deg', 'HandMax_deg'):
                gate = get('HandRMS_deg/gate_active_fraction')
                uniform = get('HandMax_deg/common_limit_fraction')
                if group == 'HandMax_deg' and uniform is not None and (uniform < 1.0):
                    limit = 'per-joint' if uniform == 0.0 else 'mixed'
                if gate == 0.0:
                    limit = 'off'
                elif gate is not None and 0.0 < gate < 1.0:
                    limit = 'mixed'
                pending = get('Hand/reference_pending_rate')
                if pending is not None and pending > 0.0:
                    limit = 'pending' if pending == 1.0 else 'mixed'
            cells.append(f'{end}/{limit}')
        rows.append([str(target_id), _number(metrics.get(f'Curriculum/course/target_{target_id}/stage'), precision=5), *cells, _number(get('Success/course_rate'), percent=True), _number(get('Success/final_rate'), percent=True)])
    return _table(rows)

def format_replay_episode_groups(metrics: Mapping[str, float]) -> str:
    groups = {}
    for key in metrics:
        if key.startswith('ContinuationPool/') and key.endswith('/episodes'):
            prefix = key.rsplit('/', 1)[0]
            _, target, _, source = prefix.split('/')
            groups.setdefault(int(target), {}).setdefault(source, []).append(prefix)
    if not groups:
        return 'Completed episodes this rollout: 0 (no new error/success statistics)'

    def total(prefixes, name):
        return sum((metrics[p + '/' + name] for p in prefixes))

    def weighted(prefixes, name):
        return sum((metrics[p + '/' + name] * metrics[p + '/episodes'] for p in prefixes))

    def table(source, replay):
        rows = [['Target', 'Stage', 'N', 'Pos cm', 'Rot deg', 'Hand RMS deg', 'Hand max deg', 'Course%', 'Final%'] + (['Pool% (N)'] if replay else [])]
        for target in sorted(groups):
            prefixes = groups[target].get(source, [])
            count = total(prefixes, 'episodes')
            cells = []
            for name, scale in (('pos', 100), ('rot', _DEGREES), ('hand_rms', _DEGREES), ('hand_max', _DEGREES)):
                if not count:
                    cells.append('--')
                    continue
                active = {metrics[p + '/' + name + '_limit'] >= 0 for p in prefixes}
                limit = weighted(prefixes, name + '_limit') / count
                bound = 'mixed' if len(active) > 1 else f'{limit * scale:.2f}' if limit >= 0 else 'per-joint' if limit < -1.5 else 'off'
                cells.append(f'{weighted(prefixes, name) / count * scale:.2f}/{bound}')
            row = [str(target), _number(metrics.get(f'Curriculum/course/target_{target}/stage'), precision=2), str(int(count)), *cells, f'{100 * total(prefixes, 'successes') / count:.1f}%' if count else '--', f'{100 * total(prefixes, 'finals') / count:.1f}%' if count else '--']
            if replay:
                restored = groups[target].get('pool', [])
                n = total(restored, 'episodes')
                row.append(f'{100 * total(restored, 'successes') / n:.1f}% ({int(n)})' if n else '--')
            rows.append(row)
        return _table(rows)

    def continuations():
        rows = [['Target', 'Bound stage: success% (N)']]
        for target in sorted(groups):
            prefixes = sorted(groups[target].get('pool', []), key=lambda p: int(p.split('/')[2]))
            rows.append([str(target), ' | '.join((f'{1 + 9 * int(p.split('/')[2]) / _GATE_TICKS:.2f}: {100 * metrics[p + '/successes'] / metrics[p + '/episodes']:.1f}% ({int(metrics[p + '/episodes'])})' for p in prefixes)) or '--'])
        return _table(rows)
    return 'Training (original lanes)\n' + table('original', replay=True) + '\n\nContinuation lanes (each restart binds the first gate its state does not pass)\n' + continuations()

def _natural_batches(metrics: Mapping[str, float]) -> bool:
    return 'Curriculum/course/completed_start_batches' in metrics

def _progress_credit(metrics: Mapping[str, float]) -> bool:
    return any((name.endswith('/Reward/pose_potential_credit') or name.endswith('/Reward/hand_progress_credit') for name in metrics))

def format_curriculum_progress(metrics: Mapping[str, float]) -> str:
    prefix = 'Curriculum/course/'
    cohort = prefix + 'min_target_success_ema' in metrics
    ppo = prefix + 'completed_ppo_windows' in metrics
    batches = _natural_batches(metrics)
    fields = (('stage', 'Stage', False), ('improvement_fraction', 'Required reduction', True), ('min_target_success_ema' if cohort else 'success_ema', 'Min target EMA' if cohort else 'Success EMA', True), (('completed_ppo_windows' if ppo else 'cohort_finished_fraction') if cohort else 'pending_fraction', ('Complete batches' if batches else 'Target PPO windows' if ppo else 'Cohort done') if cohort else 'Window fill(mean)', not ppo))
    if not any((prefix + name in metrics for name, _, _ in fields)):
        return ''
    cells = [f'{label} {_number(_measured(metrics.get(prefix + name)), percent=percent, precision=5 if name == 'stage' else 2)}' for name, label, percent in fields]
    return 'Curriculum | ' + ' | '.join(cells[:2]) + '\n           | ' + ' | '.join(cells[2:])

def _measured(value):
    return None if value is not None and math.isnan(value) else value

def format_target_progress(metrics: Mapping[str, float]) -> str:
    if 'ContinuationPool/updated' in metrics:
        return ''
    cohort = 'Curriculum/course/min_target_success_ema' in metrics
    ppo = 'Curriculum/course/completed_ppo_windows' in metrics
    per_target = any((name.startswith('Curriculum/course/target_') and name.endswith('/progress_tick') for name in metrics))
    batches = _natural_batches(metrics)
    credit = _progress_credit(metrics)
    rows = [['Target', 'dPos ref cm', 'dRot ref deg', 'SE3 credit' if credit else 'SE3 gain', 'Hand credit' if credit else 'Hand gain']]
    if cohort:
        rows[0].extend(['Gate EMA', 'Last batch episodes' if batches else 'Last PPO episodes' if ppo else 'Cohort done%'])
    if per_target:
        rows[0].extend(['Stage', 'Epoch'])
    for target_id in target_ids(metrics):
        prefix = f'Targets/{target_id}/'
        deltas = []
        for group in ('Position_cm', 'Rotation_deg'):
            reference = metrics.get(prefix + group + '/contact_reference')
            end = metrics.get(prefix + group + '/episode_end')
            if reference is None or end is None:
                deltas.append('--')
            else:
                value = reference - end
                deltas.append(f'{value:+.2f}' if math.isfinite(value) else _number(value))
        rows.append([str(target_id), *deltas, _gain(metrics.get(prefix + ('Reward/pose_potential_credit' if credit else 'Reward/se3_progress_gain'))), _gain(metrics.get(prefix + ('Reward/hand_progress_credit' if credit else 'Reward/hand_progress_gain')))])
        if cohort:
            gate = f'Curriculum/course/target_{target_id}/'
            finished, quota = (metrics.get(gate + 'finished'), metrics.get(gate + 'quota'))
            rows[-1].extend([_number(_measured(metrics.get(gate + 'success_ema')), percent=True), _number(metrics.get(gate + 'last_window_episodes'), precision=0) if ppo else _number(finished / quota if finished is not None and quota else None, percent=True)])
        if per_target:
            gate = f'Curriculum/course/target_{target_id}/'
            rows[-1].extend([_number(metrics.get(gate + 'stage'), precision=5), _number(metrics.get(gate + 'epoch'), precision=0)])
    return _table(rows) if len(rows) > 1 else ''

def _gain(value: float | None) -> str:
    return f'{value:.4f}' if value is not None and math.isfinite(value) else _number(value)

def _curriculum_targets(metrics: Mapping[str, float]) -> list[int]:
    return sorted({int(match[1]) for key in metrics if (match := _CURRICULUM_TARGET.match(key))})

def format_curriculum_evidence(metrics: Mapping[str, float]) -> str:
    ids = _curriculum_targets(metrics)
    if not ids or not _natural_batches(metrics):
        return ''
    header = ['Target', 'Complete batches', 'Last batch episodes', 'Gate EMA', 'Pending batches', 'Pending ep done/all']
    margin = _measured(metrics.get(f'Curriculum/course/target_{ids[0]}/margin_rate_threshold'))
    if margin is not None:
        header += [f'Margin EMA (>={margin:.0%})', 'Success m q25/50/75', 'Next-tick pass pos/rot/hand/contact']
    rows = [header]
    for target_id in ids:
        prefix = f'Curriculum/course/target_{target_id}/'

        def count(name):
            return _number(_measured(metrics.get(prefix + name)), precision=0)
        row = [str(target_id), f'{count('epoch_windows')}/{count('promotion_min_windows')}', count('last_window_episodes'), _number(_measured(metrics.get(prefix + 'success_ema')), percent=True), count('pending_batches'), f'{count('pending_batch_finished')}/{count('pending_batch_episodes')}']
        if margin is not None:
            monitor = prefix + 'success_margin/'

            def value(name, percent=False):
                return _number(_measured(metrics.get(monitor + name)), percent=percent)
            hand = _measured(metrics.get(monitor + 'pass_hand_joints'))
            contact = _measured(metrics.get(monitor + 'pass_contact'))
            row += [_number(_measured(metrics.get(prefix + 'margin_ema')), percent=True), f'{value('m_q25')}/{value('m_q50')}/{value('m_q75')}', f'{value('pass_position', True)}/{value('pass_rotation', True)}/' + ('off' if hand is None else _number(min(hand, _measured(metrics.get(monitor + 'pass_hand_rms')) or 0.0), percent=True)) + '/' + ('off' if contact is None else _number(contact, percent=True))]
        rows.append(row)
    return _table(rows)

def format_global_grasp(metrics: Mapping[str, float]) -> str:
    fields = (('Contact', 'Metrics/contact_ready_rate', True, 1.0), ('Established', 'Metrics/grasp_established_rate', True, 1.0), ('Grasp stable(task)', 'Metrics/grasp_stable_rate', True, 1.0), ('Prelift', 'Metrics/grasp/target_prelift_reached_rate', True, 1.0), ('Drop term.', 'Episode_Termination/object_dropped', True, 1.0))
    if 'Metrics/object_clearance_m' in metrics:
        fields += (('Clearance cm', 'Metrics/object_clearance_m', False, 100.0), ('Obj-table N', 'Metrics/object_table_contact_force_n', False, 1.0), ('Obj-table end', 'Metrics/object_table_contact_rate', True, 1.0), ('Airborne end', 'Metrics/grasp/airborne_ready_rate', True, 1.0))
    else:
        fields += (('Height cm', 'Metrics/relative_object_height_m', False, 100.0),)
    if not any((key in metrics for _, key, _, _ in fields)):
        return ''
    values = [_number(metrics[key] * scale if key in metrics else None, percent=percent) for _, key, percent, scale in fields]
    return _table([[label for label, _, _, _ in fields], values])

def format_hand_calibration(metrics: Mapping[str, float]) -> str:
    rows = [['Target', 'Hand calibration', 'Success holds']]
    phases = {1: 'collecting holds', 3: 'fitted / frozen'}
    for target_id in _curriculum_targets(metrics):
        prefix = f'Curriculum/course/target_{target_id}/'
        phase = metrics.get(prefix + 'hand_calibration_phase')
        if phase is None:
            continue

        def count(name):
            return _number(_measured(metrics.get(prefix + name)), precision=0)
        holds = 'fitted' if phase >= 2 else f'{count('hand_calibration_samples')}/{count('hand_calibration_required_samples')}'
        entry_stage = metrics.get(prefix + 'hand_calibration_stage', 8)
        if phase == 0:
            stage = metrics.get(prefix + 'stage', 0)
            label = f'reach stage {entry_stage:g}' if stage < entry_stage else f'stage {entry_stage:g} stability'
        else:
            label = phases.get(phase, 'unknown')
        rows.append([str(target_id), label, holds])
    return _table(rows) if len(rows) > 1 else ''

def format_console_details(metrics: Mapping[str, float]) -> str:
    sections = []
    curriculum = format_curriculum_progress(metrics)
    if curriculum:
        sections.append(curriculum)
    progress_note = 'discounted credits are episode totals before x4' if _progress_credit(metrics) else 'gains are unweighted episode totals'
    for title, formatter in (('Errors by target (episode means / their success limits; counts across all ranks)' if 'ContinuationPool/updated' in metrics else 'Errors to final goal (episode means / their success limits; may include earlier stages)', format_target_tables), (f'Target progress (+delta = reference error - end error; {progress_note})', format_target_progress), ('Curriculum evidence (promote after the minimum complete batches at the EMA gate and, if shown, at the stochastic training floor; otherwise keep practicing; pending batches wait for every episode)', format_curriculum_evidence), ('Hand entry calibration (successful continuous holds; fitted baseline starts the hand course)', format_hand_calibration), ('Global grasp (all targets)', format_global_grasp)):
        content = formatter(metrics)
        if content:
            sections.append(title + '\n' + content)
    return '\n\n'.join(sections)
import io
import statistics
from contextlib import redirect_stdout
from rsl_rl.utils.logger import Logger
from ...core.rl.episode_metrics import divert_target_metrics, diverts_target_metrics, episode_means, expand_tables, write_scalar_metrics

def log_console(logger, it, start_it, total_it, collect_time, learn_time, loss_dict, learning_rate, action_std, rnd_weight, print_minimal=False, width=80, pad=40) -> None:
    metrics = readable_metrics(expand_tables(episode_means(logger)))
    if 'ContinuationPool/updated' in loss_dict:
        metrics.update({key: value for key, value in loss_dict.items() if key.startswith('ContinuationPool/')})
    provider = logger.curriculum_metrics_provider
    if provider is not None:
        metrics.update({f'Curriculum/course/{key}': value for key, value in provider().items()})
    write_scalar_metrics(logger, metrics, it)
    # The upstream writer receives the loss entries without the per-target ones of a run above the per-target limit
    # (the same entries otherwise); the console below reads the full loss_dict.
    tensorboard_loss = divert_target_metrics(logger, loss_dict, loss=True)
    logger.ep_extras = []
    if not logger._target_layout_written:
        ids = logger.target_ids
        # The layout charts per-target tags, which a run above the per-target limit keeps out of TensorBoard.
        if ids and hasattr(logger.writer, 'add_custom_scalars') and (logger.logger_type == 'tensorboard') and not diverts_target_metrics(logger):
            logger.writer.add_custom_scalars(custom_scalar_layout(ids))
            logger._target_layout_written = True
    tables = format_console_details(metrics)
    if not target_ids(metrics):
        Logger.log(logger, it=it, start_it=start_it, total_it=total_it, collect_time=collect_time, learn_time=learn_time, loss_dict=tensorboard_loss, learning_rate=learning_rate, action_std=action_std, rnd_weight=rnd_weight, print_minimal=print_minimal, width=width, pad=pad)
        return
    captured = io.StringIO()
    try:
        with redirect_stdout(captured):
            Logger.log(logger, it=it, start_it=start_it, total_it=total_it, collect_time=collect_time, learn_time=learn_time, loss_dict=tensorboard_loss, learning_rate=learning_rate, action_std=action_std, rnd_weight=rnd_weight, print_minimal=True, width=width, pad=pad)
    except Exception:
        print(captured.getvalue(), end='', flush=True)
        raise
    reward = f'{statistics.mean(logger.rewbuffer):.2f}' if logger.rewbuffer else '--'
    print(f'\nPPO {it}/{total_it} | Mean return {reward} | Iteration {collect_time + learn_time:.2f}s', flush=True)
    if 'continuation_pool_pool_states' in loss_dict:
        targets = [t for t in logger.target_ids if f'continuation_pool_pool/{t}/states' in loss_dict]
        cells, offered = ([], [])
        for target in targets:
            prefix = f'continuation_pool_pool/{target}/'
            stage = loss_dict[prefix + 'best_next_stage']
            binds = '/'.join((f'{loss_dict[prefix + name]:.0f}' for name in ('bind_current', 'bind_next', 'bind_beyond')))
            cells.append(f'{target}: {loss_dict[prefix + 'states']:.0f} states, bind current/next/beyond {binds}, ' + 'best next gate ' + (f'{stage:.2f}' if stage > 0 else '--') + f', age {loss_dict[prefix + 'mean_age']:.0f}')
            counts = [loss_dict.get(f'continuation_pool_yield/{target}/original/{name}', 0) for name in ('candidates', 'admitted')]
            offered.append(f'{target}: {counts[0]:.0f}/{counts[1]:.0f}')
        print(f'Replay pool | steps original/pool {100 * loss_dict['continuation_pool_source_original']:.0f}%/{100 * loss_dict['continuation_pool_source_pool']:.0f}% | ' + ' | '.join(cells), flush=True)
        if offered:
            print('Pool candidates offered/admitted | ' + ' | '.join(offered), flush=True)
        names = ('next_tick_bonus_episodes', 'next_tick_bonus_ineligible_episodes', 'next_tick_bonus_blocked_episodes')
        bonus, nonzero = ([], False)
        for target in targets:
            counts = {(source, name): loss_dict.get(f'continuation_pool_outcome/{target}/{source}/{name}', 0) for source in ('original', 'pool') for name in ('completed_episodes', *names)}
            nonzero |= any((counts[source, name] > 0 for source in ('original', 'pool') for name in names))
            bonus.append(f'{target}: original {counts['original', 'next_tick_bonus_episodes']:.0f}/{counts['original', 'completed_episodes']:.0f}, pool {counts['pool', 'next_tick_bonus_episodes']:.0f}/{counts['pool', 'completed_episodes']:.0f} ({counts['pool', 'next_tick_bonus_ineligible_episodes']:.0f} ineligible, {counts['pool', 'next_tick_bonus_blocked_episodes']:.0f} withheld)')
        if nonzero:
            print('Next-tick bonus paid/completed | ' + ' | '.join(bonus), flush=True)
    if 'actual_pose_std_latent' in loss_dict:
        print(f'Policy std (latent) | pose/hand {loss_dict['actual_pose_std_latent']:.4f}/{loss_dict['actual_hand_std_latent']:.4f}', flush=True)
    if tables and (not print_minimal):
        print(tables, flush=True)
