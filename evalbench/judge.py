"""The training line's success and failure rules, on the simulated state.

An episode succeeds on this chain, every hold 12 control steps in which each physics tick qualifies:

1. ``A0``: the thumb's and another finger's tip pad are loaded by the object;
2. ``A10``: the reference grasp clears the table at the object's current pose, or step 3's condition holds;
3. ``B10``: the final palm and tip-pad bands with two of the target's reference fingers loaded, 12 steps in a row;
4. the lift rows ``11`` .. ``12``: hand off the table, the object at the lift height and the grasp kept within each
   row's bands, 12 steps per row counted over the episode (a break keeps the count).

A start whose reference grasp already clears the table begins at step 3. It fails when the smoothed total force on the
table or on the object reaches its limit, when the object falls below the table top or leaves the workspace, or after
15 s. The training's other rows only pay reward: every success implies them. Thresholds come from the checkpoint's
contract; geometry is in the environment frame (origin on the table top).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scene import DECIMATION, FINGERS, PHYSICS_HZ

HOLD_STEPS = 12
# manipulation/tasks/functional_grasping/stages/adjustontable: table_support.py, out_of_bounds.py, ladder.py.
SUPPORT_X_M, SUPPORT_Y_M, BELOW_TOP_M = (-0.24, 0.29), (-0.34, 0.34), 0.005
WORKSPACE_X_M, WORKSPACE_Y_M = (-0.45, 0.50), (-0.55, 0.55)
RESTING_ALLOWANCE_M = 0.001
LIFT_ROWS = ("11", "11.2", "11.4", "11.6", "11.8", "12")


def rotation(q: np.ndarray) -> np.ndarray:
    """The rotation matrices of xyzw quaternions (..., 4)."""
    x, y, z, w = np.moveaxis(np.asarray(q, dtype=float) / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).reshape(*x.shape, 3, 3)


def angle(relative: np.ndarray) -> np.ndarray:
    """The rotation angle of rotation matrices (..., 3, 3), accurate near 0 and pi."""
    skew = np.stack((relative[..., 2, 1] - relative[..., 1, 2], relative[..., 0, 2] - relative[..., 2, 0],
                     relative[..., 1, 0] - relative[..., 0, 1]), -1)
    return np.arctan2(np.linalg.norm(skew, axis=-1), np.trace(relative, axis1=-2, axis2=-1) - 1.0)


class Target:
    """One target's grasp and the judge's data for it (export.py ``targets.npz``)."""

    def __init__(self, targets: dict, index: int) -> None:
        get = lambda name: targets[f"{index}_{name}"]  # noqa: E731
        self.index, self.palm, self.hand_q, self.fingers = index, get("palm"), get("hand"), get("fingers")
        self.palm_rotation = rotation(self.palm[3:])
        self.pad_offset, self.pad_rotation = targets["pad_offset"], rotation(get("pad_reference"))
        self.origin, self.centre, shape = get("way_origin"), get("way_centre"), get("way_shape").astype(int)
        self.spacing, scale = float(targets["spacing"]), float(targets["unit"])
        ends = np.cumsum(shape.prod(-1))
        self.grids = [values.reshape(size) * scale for values, size in zip(np.split(get("way_data"), ends[:-1]), shape)]
        # The reference hand, the palm and the tool at the final grasp, object frame.
        self.points = np.concatenate((targets["shared_points"] @ self.palm_rotation.T + self.palm[:3], get("points")))

    def _excess(self, finger: int, point: np.ndarray) -> float:
        """The detour around the object beyond the straight way to the pad's final place [m]."""
        grid, low, centre = self.grids[finger], self.origin[finger], self.centre[finger]
        size, delta = np.array(grid.shape), point - centre
        high = low + self.spacing * (size - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            exits = np.where(delta > 0, (high - centre) / delta, np.where(delta < 0, (low - centre) / delta, np.inf))
        g = np.clip((centre + delta * np.clip(exits.min(), 0.0, 1.0) - low) / self.spacing, 0, size - 1)
        i = np.minimum(g.astype(int), size - 2)
        cell = grid[i[0]:i[0] + 2, i[1]:i[1] + 2, i[2]:i[2] + 2]
        for t in g - i:
            cell = (1 - t) * cell[0] + t * cell[1]
        return float(cell)

    def errors(self, object_position, object_rotation, palm_position, palm_rotation, tip_position,
               tip_rotation) -> np.ndarray:
        """(4,) the palm's distance [m] and angle [rad] to the final grasp, the tip pads' worst way [m] and angle."""
        to_object = lambda p: (p - object_position) @ object_rotation  # noqa: E731
        palm = np.linalg.norm(to_object(palm_position) - self.palm[:3])
        turn = angle(self.palm_rotation.T @ object_rotation.T @ palm_rotation)
        pads = to_object(tip_position + np.einsum("nij,nj->ni", tip_rotation, self.pad_offset))
        way = max(np.linalg.norm(pads[f] - self.centre[f]) + self._excess(f, pads[f]) for f in range(len(FINGERS)))
        pad_turn = angle(np.swapaxes(self.pad_rotation, -1, -2) @ object_rotation.T @ tip_rotation).max()
        return np.array([palm, turn, way, pad_turn])


@dataclass
class Sample:
    """One physics tick: the state after it and its contact forces (scene.Scene.geom_row rows; object, table)."""

    object_position: np.ndarray
    object_rotation: np.ndarray
    palm_position: np.ndarray
    palm_rotation: np.ndarray
    tip_position: np.ndarray
    tip_rotation: np.ndarray
    pad_object_force: np.ndarray
    """(5,) the object's force on each tip pad [N]."""
    finger_object_force: np.ndarray
    """(5,) the largest object force on one body of each finger [N]."""
    object_force: float
    """The summed object force of every robot body [N]."""
    table_force: float


class Judge:
    """One episode's verdict: ``tick`` after every physics step, ``step`` after every control step."""

    def __init__(self, contract: dict, target: Target, object_hull: np.ndarray, height_target: float) -> None:
        shared, stage = contract["shared"], contract["stage"]
        rows = {row["name"]: row for row in stage["ladder"]["layout"]["rows"]}
        bands = lambda row, kind, names: np.array([rows[row][f"{kind}_{name}"] for name in names])  # noqa: E731
        final = ("palm_position_m", "palm_rotation_rad", "pad_way_m", "pad_angle_rad")
        self.final = np.array([rows["B10"][name] for name in final])
        self.near = np.array([rows["B8"][name] for name in final[:2]])
        self.reach = rows["A10"]["depth_m"]
        window = ("position_m", "rotation_rad", "pad_way_m", "pad_angle_rad", "height_m")
        self.lift = {row: bands(row, "window", window) for row in LIFT_ROWS}
        self.load = float(shared["contact_surfaces"]["finger_force_threshold_n"])
        rules, safety = shared["table_rules"], stage["hand_object_safety"]
        self.touch = rules["hand_table_allowance_n"]
        self.limits = np.array([safety["backstop_force_n"], rules["table_force_ema_limit_n"]])
        self.smoothing = np.array([safety["backstop_ema_alpha"], rules["table_force_ema_alpha"]])
        self.horizon = round(stage["success_holds"]["episode_timeout_s"] * PHYSICS_HZ / DECIMATION)
        self.target, self.hull, self.height_target = target, object_hull, height_target
        self.stage, self.steps, self.outcome = "A0", 0, None
        self.counts = dict.fromkeys(("A0", "A10", "B10", *LIFT_ROWS), 0)
        self.force = np.zeros(2)
        self.fallen = False
        self.errors = np.full(4, np.nan)
        self._qualified: list[dict] = []

    def begin(self, sample: Sample) -> None:
        """The start scan: a reference grasp that clears the table needs no approach phase."""
        state = self._geometry(sample)
        if state["reachable"] and state["supported"]:
            self.stage = "B10"

    def _geometry(self, s: Sample) -> dict:
        self.errors = self.target.errors(s.object_position, s.object_rotation, s.palm_position, s.palm_rotation,
                                         s.tip_position, s.tip_rotation)
        x, y, z = s.object_position
        up = s.object_rotation[2]
        height, clearance = z + (self.target.points @ up).min(), z + (self.hull @ up).min()
        depth = max(0.0, -height)
        if not (self.errors[:2] <= self.near).all():
            depth = max(depth, clearance - height - RESTING_ALLOWANCE_M)
        return {"reachable": depth <= self.reach,
                "supported": SUPPORT_X_M[0] <= x <= SUPPORT_X_M[1] and SUPPORT_Y_M[0] <= y <= SUPPORT_Y_M[1]
                and z >= -BELOW_TOP_M}

    def tick(self, s: Sample) -> None:
        state = self._geometry(s)
        self.force += self.smoothing * (np.array([s.object_force, s.table_force]) - self.force)
        self.overload = self.force >= self.limits
        self.fallen |= not s.object_position[2] >= -BELOW_TOP_M
        clear = state["supported"] and not self.overload.any()
        loaded = s.finger_object_force >= self.load
        pads = s.pad_object_force >= self.load
        row = {"A0": clear and bool(pads[0] and pads[1:].any()),
               "B10": clear and bool((self.errors <= self.final).all()) and (loaded & self.target.fingers).sum() >= 2,
               "A10": clear and state["reachable"]}
        for name, band in self.lift.items():
            row[name] = bool(s.table_force <= self.touch and (self.errors <= band[:4]).all()
                             and abs(self.height_target - s.object_position[2]) <= band[4])
        self._qualified.append(row)

    def step(self, object_position: np.ndarray) -> str | None:
        """The control step's verdict: None while the episode goes on, else its outcome."""
        ticks, self._qualified = self._qualified, []
        self.steps += 1
        x, y = object_position[:2]
        if not np.isfinite(object_position).all():
            self.outcome = "solver_fault"
        elif self.overload[1]:
            self.outcome = "hand_table_overload"
        elif self.overload[0]:
            self.outcome = "hand_object_overload"
        elif self.fallen or not (WORKSPACE_X_M[0] <= x <= WORKSPACE_X_M[1] and WORKSPACE_Y_M[0] <= y <= WORKSPACE_Y_M[1]):
            self.outcome = "object_out_of_bounds"
        else:
            self._advance({name: all(tick[name] for tick in ticks) for name in ticks[0]})
            if self.outcome is None and self.steps >= self.horizon:
                self.outcome = "time_out"
        return self.outcome

    def _advance(self, held: dict) -> None:
        stage, counts = self.stage, self.counts
        qualifies = held[stage] or (stage == "A10" and held["B10"])
        if stage in LIFT_ROWS:
            counts[stage] += qualifies
        else:
            counts[stage] = counts[stage] + 1 if qualifies else 0
        if counts[stage] >= HOLD_STEPS:
            order = list(counts)
            if stage == order[-1]:
                self.outcome = "success"
            else:
                self.stage = order[order.index(stage) + 1]


__all__ = ["HOLD_STEPS", "Judge", "LIFT_ROWS", "Sample", "Target", "angle", "rotation"]
