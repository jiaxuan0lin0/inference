"""Simulator-independent measurements and acceptance for native settled banks."""
from __future__ import annotations

import numpy as np


def validate_sampling_controls(controls):
    for key in ("max_attempts_per_object",):
        if type(controls.get(key)) is not int or controls[key] < controls["minimum_accepted"]:
            raise ValueError("Settled attempts must cover the requested accepted count")
    for key in ("max_verify_shift_m", "max_verify_rotation_rad", "max_bottom_gap_m", "max_penetration_m"):
        value = controls.get(key)
        if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
            raise ValueError("Settled sampling requires explicit finite acceptance limits")
    return controls


def accepted_measurement(row, controls):
    """Require stability and actual support, including finite unit orientation."""
    validate_sampling_controls(controls)
    q = np.asarray(row["quaternion_xyzw"], dtype=np.float64)
    names = ("max_speed_m_s", "max_spin_rad_s", "verify_shift_m", "verify_rotation_rad",
             "bottom_gap_m", "table_margin_m")
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1.) > .001:
        return False
    if any(type(row[name]) not in (int, float) or not np.isfinite(row[name]) for name in names):
        return False
    return (0 <= row["max_speed_m_s"] <= controls["max_speed_m_s"]
            and 0 <= row["max_spin_rad_s"] <= controls["max_spin_rad_s"]
            and 0 <= row["verify_shift_m"] <= controls["max_verify_shift_m"]
            and 0 <= row["verify_rotation_rad"] <= controls["max_verify_rotation_rad"]
            and -controls["max_penetration_m"] <= row["bottom_gap_m"] <= controls["max_bottom_gap_m"]
            and row["table_margin_m"] >= 0)
