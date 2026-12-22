"""Arm and bracket contacts of the FR3-mounted hand: their table forces join the hand's in the table safety (the same
detection, cost and overload thresholds); their object contacts are allowed per body and logged, and their summed force
joins the hand/object backstop (object_safety.py).

The arm and bracket bodies are extra robot rows of the tracker's contact sensing (core/sensing/contact_sensing.py: one
pass over Newton's contact rows per physics tick, the rows' summed normal force per partner). Its finalize kernel writes
the per-body table forces, the summed object force and the contact counts; this monitor is a view of them. ``drain``
gives the per-update rates as [sum, count] pairs (the logger pools them over ranks): the share of environment ticks with
an arm/bracket-table and an arm/bracket-object contact above the table allowance.
"""

from __future__ import annotations

from manipulation.tasks.functional_grasping.core.scene.scene_cfg import ARM_CONTACT_BODY_NAMES, ARM_CONTACT_SENSOR_NAMES
from manipulation.tasks.functional_grasping.core.sensing.contact_sensing import ContactRow, ContactSensing


def arm_contact_rows() -> tuple[ContactRow, ...]:
    """The FR3 link 4-7 and bracket bodies as contact rows (every collision shape of each body)."""
    return tuple(ContactRow(name, body) for name, body in zip(ARM_CONTACT_SENSOR_NAMES, ARM_CONTACT_BODY_NAMES,
                                                              strict=True))


class ArmContactMonitor:
    def __init__(self, sensing: ContactSensing) -> None:
        if sensing.layout.arm_rows != len(ARM_CONTACT_BODY_NAMES):
            raise ValueError("The contact sensing has no arm and bracket rows.")
        self._sensing = sensing
        self._num_envs = sensing.num_envs
        # The tick's summed arm / bracket object force [N] (the hand/object backstop's arm part, object_safety.py).
        self.object_total = sensing.arm_object_total_n
        self._ticks = 0

    def tick(self) -> None:
        """Count a sampled tick (the rates' denominator): its per-body table forces (``arm_table_n``) join the table
        safety, its summed object force ``object_total`` the hand/object backstop (safety_tick.py); the arm's object
        contacts are allowed per body."""
        self._ticks += 1

    def clear(self) -> None:
        """Drop the sampled totals (a logger update that writes nothing: core/rl/task_logger.py)."""
        self._sensing.arm_totals.zero_()
        self._ticks = 0

    def drain(self) -> dict[str, list[float]]:
        table, obj = self._sensing.arm_totals.cpu().tolist()
        samples = float(self._ticks * self._num_envs)
        self.clear()
        return {"Metrics/arm_table_contact_rate": [table, samples], "Metrics/arm_object_contact_rate": [obj, samples]}


__all__ = ["ArmContactMonitor", "arm_contact_rows"]
