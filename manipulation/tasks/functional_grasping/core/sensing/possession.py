from __future__ import annotations

from collections.abc import Sequence

import torch

POSSESSION_MIN_FINGERS = 2

POSSESSION_RULE = "two_distinct_fingers_accepted_surface_0p1n_palm_excluded"


def possession_contacts(
    finger_forces_n: torch.Tensor, *, force_threshold_n: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Possession S2 from the per-finger Object loads (N, 5): the fingers carrying at least ``force_threshold_n`` and
    whether at least ``POSSESSION_MIN_FINGERS`` distinct fingers do - only reviewed inner/side surfaces, the palm is not a finger and the
    thumb is not required. Both stages establish, retain and certify with it."""

    if finger_forces_n.ndim != 2 or finger_forces_n.shape[1] != len(POSSESSION_FINGER_NAMES):
        raise ValueError("finger_forces_n must have shape (N, 5 fingers).")
    touching = finger_forces_n >= force_threshold_n
    return touching, touching.sum(dim=1) >= POSSESSION_MIN_FINGERS


POSSESSION_FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


def possession_finger_index(sensor_names: Sequence[str]) -> tuple[int, ...]:
    """Map each hand-body contact sensor to its finger; the palm maps to -1."""

    index = []
    for name in sensor_names:
        prefix = name.split("_", 1)[0]
        if prefix == "palm":
            index.append(-1)
        elif prefix in POSSESSION_FINGER_NAMES:
            index.append(POSSESSION_FINGER_NAMES.index(prefix))
        else:
            raise ValueError(f"Contact sensor {name!r} belongs to no finger and is not the palm.")
    if set(index) - {-1} != set(range(len(POSSESSION_FINGER_NAMES))):
        raise ValueError("Possession needs contact sensors on every finger.")
    return tuple(index)


def possession_finger_forces(
    object_body_forces_n: torch.Tensor, sensor_columns: torch.Tensor, finger_ids: torch.Tensor,
) -> torch.Tensor:
    """Sum per-body Object load magnitudes over each whole finger.

    ``sensor_columns``/``finger_ids`` list the finger sensors (the palm is
    omitted) and their fingers; integer indexing keeps this free of device
    synchronization. Magnitudes are added after the per-body norm, so
    opposing loads on different segments of one finger cannot cancel.
    """

    forces = object_body_forces_n.new_zeros(
        (object_body_forces_n.shape[0], len(POSSESSION_FINGER_NAMES))
    )
    return forces.index_add_(1, finger_ids, object_body_forces_n.index_select(1, sensor_columns))

