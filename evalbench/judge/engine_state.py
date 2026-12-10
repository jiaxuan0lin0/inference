"""The judges' and the sensing tiers' input from builder A's MuJoCo engine: one tick's ``TickState`` of every lane.

    states = EngineStates(engine, layout)        # once per engine (the body order and the contact lookups are checked)
    state = states.read()                        # after every engine.step(): TickState of all lanes

The mapping (evalbench/engine/engine.py API):

* joints: ``engine.q`` / ``engine.qd`` - canonical FR3 + SHARPA order, as RobotLayout.joint_names;
* bodies: ``engine.body_link_poses()`` in the IsaacLab robot body order (checked against RobotLayout.body_names); the
  link velocities only of the palm and fr3_link8 (the sensor model's readers; the judges read no body velocity), the
  other rows zero;
* the FR3 base: the lane's fixed root body pose (the episode's table-height shift included), zero velocity;
* the object: ``object_root_pose()`` (the root ORIGIN, not the centre of mass), ``object_velocity()`` (linear at that
  origin), the lane model's current object mass (the episode's physics draw);
* contacts: ``engine.contacts(lane)`` (side a the robot body, the normal from b into a, the normal force >= 0): the
  force on the robot body is ``normal_force * normal`` - the PhysX raw convention ContactStreams.from_arrays takes; a
  contact's sensed body is the lane's ``geom_robot`` of its a-geom, its partner the ``geom_partner`` of its b-geom
  (0 Object, 1 Table); the object-table force is the summed force on the Object from the Table.

PhysX difference (judge_compare.py trace, 2026-11-29): IsaacLab's boundary tick (sync_latest, after the 4th physics step)
reads the hand's raw contact buffer of the PREVIOUS tick (core/sensing/hand_contact_view.HandContactView.contact_data
caches per _sim_step_counter, which the last step of a control step does not advance) while its force matrix is fresh;
the engine's contacts are every tick's own.
"""
from __future__ import annotations

import numpy as np
import torch

from manipulation.robots import SHARPA_PALM_BODY_NAME
from manipulation.robots.fr3_sharpa_geometry import FR3_FLANGE_BODY_NAME

from .shim import ContactStreams, RobotLayout, TickState

OBJECT_COLUMN, TABLE_COLUMN = 0, 1


class EngineStates:
    """Reads ``TickState`` from an evalbench.engine.Engine (module docstring)."""

    def __init__(self, engine, layout: RobotLayout, device="cpu") -> None:
        if tuple(engine.assets.body_names) != tuple(layout.body_names):
            raise ValueError("The engine's robot bodies are not in the layout's (IsaacLab) order.")
        self.engine, self.layout, self.device = engine, layout, torch.device(device)
        self._palm = layout.body_index(SHARPA_PALM_BODY_NAME)
        self._link8 = layout.body_index(FR3_FLANGE_BODY_NAME)

    def contacts(self) -> ContactStreams:
        """Every lane's last-tick contacts as one ContactStreams (the engine keeps one contact batch per lane)."""
        engine = self.engine
        parts = {"lane": [], "body": [], "partner": [], "position": [], "normal": [], "force": []}
        object_table = np.zeros((engine.num_lanes, 3))
        for lane, ln in enumerate(engine.lanes):
            c = None if ln is None else ln.contacts
            if c is None or not len(c):
                continue
            body, partner = ln.geom_robot[c.geom_a], ln.geom_partner[c.geom_b]
            keep = (body >= 0) & (partner >= 0)
            parts["lane"].append(np.full(int(keep.sum()), lane))
            parts["body"].append(body[keep])
            parts["partner"].append(partner[keep])
            parts["position"].append(c.position[keep])
            parts["normal"].append(c.normal[keep])
            parts["force"].append(c.normal_force[keep])
            on_object = (ln.geom_partner[c.geom_a] == OBJECT_COLUMN) & (ln.geom_partner[c.geom_b] == TABLE_COLUMN)
            object_table[lane] = (c.normal[on_object] * c.normal_force[on_object, None]).sum(0)
        joined = {k: (np.concatenate(v) if v else np.zeros((0, 3) if k in ("position", "normal") else 0))
                  for k, v in parts.items()}
        return ContactStreams.from_arrays(self.layout, engine.num_lanes, lane=joined["lane"], robot_body=joined["body"],
                                          partner=joined["partner"], position=joined["position"],
                                          normal_into_robot=joined["normal"], normal_force=joined["force"],
                                          object_table_force=object_table, device=self.device)

    def read(self) -> TickState:
        engine, n = self.engine, self.engine.num_lanes
        t = lambda value: torch.as_tensor(np.asarray(value), dtype=torch.float32, device=self.device)  # noqa: E731
        body_vel = torch.zeros(n, len(self.layout.body_names), 6, device=self.device)
        body_vel[:, self._palm] = t(engine.body_link_velocity(SHARPA_PALM_BODY_NAME))
        body_vel[:, self._link8] = t(engine.body_link_velocity(FR3_FLANGE_BODY_NAME))
        mass = [0.0 if ln is None else float(ln.model.body_mass[ln.index.object_body]) for ln in engine.lanes]
        return TickState(t(engine.q), t(engine.qd), t(engine.body_link_poses()), body_vel,
                         t(engine._gather(lambda ln: engine._body_pose(ln, ln.index.root_body), (7,))),
                         torch.zeros(n, 6, device=self.device),
                         t(engine.object_root_pose()), t(engine.object_velocity()), t(mass), self.contacts())


__all__ = ["EngineStates"]
