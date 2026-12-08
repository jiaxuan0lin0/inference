"""Replicated course events at the shared PPO rollout boundary."""
from __future__ import annotations
import math
import torch
HAND_ERROR_COLUMNS = 23

def serialize_trial_rows(rows: torch.Tensor, hand_errors: torch.Tensor | None = None) -> list[list]:
    result = rows.detach().cpu().tolist()
    if hand_errors is not None:
        if hand_errors.shape != (len(result), HAND_ERROR_COLUMNS):
            raise ValueError('Hand samples must contain RMS and 22 joint errors per trial')
        samples = hand_errors.detach().cpu().tolist()
        for row, sample in zip(result, samples):
            if row[0] == 1:
                row.append(sample if all((math.isfinite(v) and v >= 0 for v in sample)) else None)
    return result

def concatenate_trial_batches(batches: list[tuple], device=None) -> tuple[torch.Tensor, torch.Tensor | None]:
    stamped, hands = ([], [])
    for batch in batches:
        rows = batch[1].detach().long()
        rows = rows if device is None else rows.to(device)
        step = torch.full((len(rows), 1), batch[0], dtype=torch.long, device=rows.device)
        stamped.append(torch.cat((step, rows), 1))
        if len(batch) == 3:
            if batch[2].shape != (len(rows), HAND_ERROR_COLUMNS):
                raise ValueError('Hand samples must contain RMS and 22 joint errors per trial')
            hands.append(batch[2].detach().to(rows.device, torch.float64))
        else:
            hands.append(None)
    if not stamped:
        return (torch.zeros((0, 1), dtype=torch.long, device=device), None)
    if all((hand is None for hand in hands)):
        return (torch.cat(stamped), None)
    return (torch.cat(stamped), torch.cat([hand if hand is not None else torch.full((len(part), HAND_ERROR_COLUMNS), math.nan, dtype=torch.float64, device=part.device) for hand, part in zip(hands, stamped)]))

class CourseSyncPart:
    """The course's gate rows (starts, finishes with their stage-8 hand samples) of every rank, merged in (step, rank)
    order into every replica."""
    EVENT_STREAMS = ('trials', 'trial_hands')

    def __init__(self, course):
        self.course = course

    def local_events(self, device):
        term = self.course
        trials, hands = concatenate_trial_batches(term._distributed_trials, device)
        return {'trials': trials, 'trial_hands': hands if hands is not None else torch.zeros((0, HAND_ERROR_COLUMNS), dtype=torch.float64, device=device)}

    def order(self, packets):
        parts = [packet['trials'] for packet in packets]
        trials = torch.cat([part for part in parts if len(part)]) if any((len(part) for part in parts)) else None
        trial_order = None if trials is None else torch.sort(trials[:, 0], stable=True).indices
        hands = None
        if any((len(packet['trial_hands']) for packet in packets)):
            hands = torch.cat([packet['trial_hands'] if len(packet['trial_hands']) else torch.full((len(packet['trials']), HAND_ERROR_COLUMNS), math.nan, dtype=torch.float64, device=packet['trials'].device) for packet in packets])[trial_order]
        return {'trials': None if trials is None else trials[trial_order, 1:], 'trial_hands': hands}

    def merge_events(self, ordered):
        term = self.course
        rows = ordered['trials']
        term.controller.observe_trial_tensor(torch.zeros((0, 0), dtype=torch.long) if rows is None else rows, ordered['trial_hands'])

    def snapshot(self):
        return {'course': self.course.controller.state_dict()}

    def rebase(self, state):
        term = self.course
        term._distributed_state_enabled = True
        term.controller.load_state_dict(state['course'])
        term._distributed_trials.clear()

    def replica_summaries(self):
        return [self.course.controller.replica_summary()]

    def after_synchronize(self):
        self.course._distributed_trials.clear()
