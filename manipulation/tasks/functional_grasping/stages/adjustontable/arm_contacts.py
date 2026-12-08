"""Arm and bracket contacts of the FR3-mounted hand: their table forces join the hand's in the table safety (the same
detection, cost and overload thresholds); their object contacts are allowed per body and logged, and their summed force
joins the hand/object backstop (object_safety.py).

One combined PhysX contact view over the arm/bracket sensors (core/sensing/hand_contact_view.py) and one Warp kernel
over the environments per physics tick: the per-body table force magnitudes for the safety (whose own step peaks the
critic reads) and the contact counts. ``drain`` gives the per-update rates as [sum, count] pairs (the
logger pools them over ranks): the share of environment ticks with an arm/bracket-table and an arm/bracket-object
contact above the table allowance.
"""

from __future__ import annotations

import torch
import warp as wp

from manipulation.tasks.functional_grasping.core.kernels.launch import CachedLaunch
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import ARM_CONTACT_SENSOR_NAMES

wp.set_module_options({"enable_backward": False})


@wp.kernel
def arm_contact_kernel(
    matrix: wp.array3d(dtype=wp.float32), timestamp: wp.array(dtype=wp.float32), bodies: int, envs: int,
    table_column: int, object_column: int, detection_force: float,
    table_forces: wp.array2d(dtype=wp.float32), object_total: wp.array(dtype=wp.float32),
    totals: wp.array(dtype=wp.float64),
):
    n = wp.tid()
    valid = timestamp[n] > 0.0
    table_sum = float(0.0)
    object_sum = float(0.0)
    object_peak = float(0.0)
    for b in range(bodies):
        row = b * envs + n
        table = wp.length(wp.vec3(matrix[row, table_column, 0], matrix[row, table_column, 1],
                                  matrix[row, table_column, 2]))
        obj = wp.length(wp.vec3(matrix[row, object_column, 0], matrix[row, object_column, 1],
                                matrix[row, object_column, 2]))
        if not valid:
            table = 0.0
            obj = 0.0
        table_forces[n, b] = table
        table_sum = table_sum + table
        object_sum = object_sum + obj
        object_peak = wp.max(object_peak, obj)
    object_total[n] = object_sum
    if table_sum > detection_force:
        wp.atomic_add(totals, 0, wp.float64(1.0))
    if object_peak > detection_force:
        wp.atomic_add(totals, 1, wp.float64(1.0))


class ArmContactMonitor:
    def __init__(self, env, *, object_column: int, table_column: int, detection_force_n: float) -> None:
        self._env = env
        self._object_column = object_column
        self._table_column = table_column
        self._detection_force_n = float(detection_force_n)
        self._view = None
        self._launch = None
        device = env.device
        count = len(ARM_CONTACT_SENSOR_NAMES)
        self._table_forces = torch.zeros(env.num_envs, count, device=device)
        self._zero_object_forces = torch.zeros(env.num_envs, count, device=device)
        # The tick's summed arm / bracket object force [N] (the hand/object backstop's arm part, object_safety.py).
        self.object_total = torch.zeros(env.num_envs, device=device)
        # (ticks with a table contact, ticks with an object contact) summed over the environments, on the device; the
        # sampled ticks on the host.
        self._totals = torch.zeros(2, dtype=torch.float64, device=device)
        self._ticks = 0

    def _contact_view(self):
        if self._view is None:
            from manipulation.tasks.functional_grasping.core.sensing.hand_contact_view import HandContactView

            self._view = HandContactView(self._env, ARM_CONTACT_SENSOR_NAMES)
            self._launch = CachedLaunch(arm_contact_kernel, self._env.device)
        return self._view

    def sample(self) -> tuple[torch.Tensor, torch.Tensor]:
        """This tick's per-body table forces of the arm/bracket bodies [N] (N, bodies), and zero object forces (the
        arm's object contacts are allowed per body; their sum ``object_total`` joins the hand/object backstop)."""
        view = self._contact_view()
        matrix = wp.to_torch(view.view.get_contact_force_matrix(view._dt)).view(-1, view.filter_count, 3)
        self._launch(self._env.num_envs, (
            matrix, view._timestamp, len(view.sensor_names), self._env.num_envs, self._table_column,
            self._object_column, self._detection_force_n, self._table_forces, self.object_total, self._totals))
        self._ticks += 1
        return self._table_forces, self._zero_object_forces

    def clear(self) -> None:
        """Drop the sampled totals (a logger update that writes nothing: core/rl/task_logger.py)."""
        self._totals.zero_()
        self._ticks = 0

    def drain(self) -> dict[str, list[float]]:
        table, obj = self._totals.cpu().tolist()
        samples = float(self._ticks * self._env.num_envs)
        self._totals.zero_()
        self._ticks = 0
        return {"Metrics/arm_table_contact_rate": [table, samples], "Metrics/arm_object_contact_rate": [obj, samples]}


__all__ = ["ArmContactMonitor", "arm_contact_kernel"]
