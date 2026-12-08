from __future__ import annotations

from collections.abc import Sequence

import torch
import warp as wp

"""One PhysX contact view for all single-body hand contact sensors.

The scene keeps one Isaac Lab contact sensor per hand body. Reading them every
physics tick costs two PhysX tensor-API calls and a copy kernel per sensor,
plus one raw-contact call per palmar body. This view covers the same bodies
against the same ordered filter prims, so a physics tick needs one force-matrix
call and one raw-contact call in total. PhysX reports identical per-(body,
filter) forces and the same per-pair contact sequence in either layout.
"""


class HandContactView:
    """Body-major combined view: row ``body * num_envs + env`` of every buffer.

    Environments that have not been stepped since their reset read zero
    forces, exactly as the sensors' own buffers do (Isaac Lab skips them).
    """

    def __init__(self, env, sensor_names: Sequence[str], *, max_contact_data_count_per_prim: int = 0) -> None:
        if not sensor_names:
            raise ValueError("A combined hand contact view needs at least one sensor.")
        if type(max_contact_data_count_per_prim) is not int or max_contact_data_count_per_prim < 0:
            raise ValueError("max_contact_data_count_per_prim must be a non-negative integer.")
        self.sensor_names = tuple(sensor_names)
        self.num_envs = int(env.num_envs)
        self.device = torch.device(env.device)
        sensors = [env.scene.sensors[name] for name in self.sensor_names]
        filters = [expr.replace(".*", "*") for expr in sensors[0].cfg.filter_prim_paths_expr]
        if not filters:
            raise ValueError("Combined hand contacts require filtered sensors.")
        env_paths = list(env.scene.env_prim_paths)
        env_glob = env.scene.env_regex_ns.replace(".*", "*")
        patterns, sensor_paths = [], []
        for name, sensor in zip(self.sensor_names, sensors, strict=True):
            view = sensor.contact_view
            if [expr.replace(".*", "*") for expr in sensor.cfg.filter_prim_paths_expr] != filters:
                raise ValueError(f"Contact sensor {name!r} uses different filter prims.")
            paths = list(view.sensor_paths)
            if view.sensor_count != self.num_envs or len(paths) != self.num_envs or view.filter_count != len(filters):
                raise ValueError(f"Contact sensor {name!r} must report exactly one body per environment.")
            suffix = paths[0][len(env_paths[0]):]
            if not paths[0].startswith(env_paths[0] + "/") or any(
                path != root + suffix for path, root in zip(paths, env_paths, strict=True)
            ):
                raise ValueError(f"Contact sensor {name!r} does not follow the scene's environment order.")
            patterns.append(env_glob + suffix)
            sensor_paths.append(paths)
        self.filter_count = len(filters)
        self.capacity = max_contact_data_count_per_prim * len(sensors) * self.num_envs
        self.view = sensors[0]._physics_sim_view.create_rigid_contact_view(
            patterns, filter_patterns=[list(filters) for _ in patterns], max_contact_data_count=self.capacity,
        )
        expected = [path for paths in sensor_paths for path in paths]
        if list(self.view.sensor_paths) != expected or self.view.filter_count != self.filter_count:
            raise RuntimeError("Combined hand contact view does not match the body-major sensor layout.")
        # All scene sensors share reset and update timestamps.
        self._timestamp = wp.to_torch(sensors[0]._timestamp)
        self._dt = float(env.physics_dt)
        # The raw contact buffers of the last physics step (contact_data), read once per step.
        self._env = env
        self._contact_data_step = None
        self._contact_data = None
        self._index = torch.arange(len(sensors) * self.num_envs, device=self.device).view(len(sensors), self.num_envs).T

    def row_offset(self, sensor_name: str) -> int:
        """First row of one body in the raw count/start buffers."""
        return self.sensor_names.index(sensor_name) * self.num_envs

    def force_magnitudes(self) -> torch.Tensor:
        """Per-body filtered normal-force magnitudes, shape ``(num_envs, num_sensors, num_filters)``."""
        matrix = wp.to_torch(self.view.get_contact_force_matrix(self._dt)).view(-1, self.filter_count, 3)
        # One vector norm per (env, body, filter), as each single-body sensor
        # computed it; the old one-body sum over dim 1 was the identity.
        forces = torch.linalg.vector_norm(matrix[self._index], dim=-1)
        return torch.where((self._timestamp > 0.0)[:, None, None], forces, torch.zeros_like(forces))

    def contact_data(self):
        """Raw contact buffers ``(force, points, normals, separation, counts, starts)`` of this tick. PhysX reports the
        contacts of its last simulation step, so the tick's readers (the palmar tracker, the finger support) share one
        read per physics step (the environment's step counter): one tensor-API copy and stream synchronization instead
        of one per reader, the same buffers."""
        if not self.capacity:
            raise RuntimeError("This combined view was created without raw contact capacity.")
        step = self._env._sim_step_counter
        if self._contact_data_step != step:
            self._contact_data = self.view.get_contact_data(dt=self._dt)
            self._contact_data_step = step
        return self._contact_data

    def friction_data(self):
        """Raw friction buffers ``(forces, points, counts, starts)`` of this tick. PhysX writes them into the count /
        start buffers that ``contact_data`` uses, so read friction from a view of its own (mdp/object_axis_load.py)."""
        if not self.capacity:
            raise RuntimeError("This combined view was created without raw contact capacity.")
        # The friction read rewrites the count / start buffers: the next contact read fetches its own again.
        self._contact_data_step = None
        return self.view.get_friction_data(dt=self._dt)


__all__ = ['HandContactView']

