"""Dense tensor slots for arbitrary positive target labels."""
from __future__ import annotations

import torch

from .target_set import normalize_labels


class TargetIndex:
    """Slots follow the explicitly supplied label order; storage is O(number of labels)."""

    def __init__(self, target_ids, *, device="cpu"):
        self.target_ids = normalize_labels(target_ids)
        self.slot_of = {label: slot for slot, label in enumerate(self.target_ids)}
        self.labels = torch.tensor(self.target_ids, dtype=torch.int64, device=device)
        self._sorted_labels, self._sorted_slots = torch.sort(self.labels)

    def __len__(self):
        return len(self.target_ids)

    def slots(self, labels: torch.Tensor) -> torch.Tensor:
        """Map labels to slots, returning -1 for every unknown label."""
        if labels.dtype != torch.int64 or labels.device != self.labels.device:
            raise ValueError("Target labels must be int64 on the index device")
        positions = torch.searchsorted(self._sorted_labels, labels.contiguous())
        positions = positions.clamp_max(len(self) - 1)
        known = self._sorted_labels[positions] == labels
        return torch.where(known, self._sorted_slots[positions], torch.full_like(positions, -1))

    def labels_of(self, slots: torch.Tensor) -> torch.Tensor:
        """Map slots back to original labels, returning -1 for out-of-range slots."""
        if slots.dtype != torch.int64 or slots.device != self.labels.device:
            raise ValueError("Target slots must be int64 on the index device")
        valid = (slots >= 0) & (slots < len(self))
        return torch.where(valid, self.labels[slots.clamp(0, len(self) - 1)], torch.full_like(slots, -1))
