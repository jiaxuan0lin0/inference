"""The judge's chain: holds, cumulative lift counts, failures."""

from types import SimpleNamespace

import numpy as np
import pytest

from evalbench.judge import LIFT_ROWS, Judge, Sample

FINAL = {"palm_position_m": 0.02, "palm_rotation_rad": 0.17, "pad_way_m": 0.02, "pad_angle_rad": 0.44}
WINDOW = {"window_position_m": 0.02, "window_rotation_rad": 0.17, "window_pad_way_m": 0.02,
          "window_pad_angle_rad": 0.44, "window_height_m": 0.015}
CONTRACT = {
    "shared": {"contact_surfaces": {"finger_force_threshold_n": 0.1},
               "table_rules": {"hand_table_allowance_n": 5.0, "table_force_ema_limit_n": 100.0,
                               "table_force_ema_alpha": 0.1}},
    "stage": {"ladder": {"layout": {"rows": [{"name": "A10", "depth_m": 0.005}, {"name": "B8", **FINAL},
                                             {"name": "B10", **FINAL}, *({"name": row, **WINDOW} for row in LIFT_ROWS)]}},
              "hand_object_safety": {"backstop_force_n": 100.0, "backstop_ema_alpha": 0.1},
              "success_holds": {"episode_timeout_s": 15.0}}}


class Episode:
    """A judge fed with states given by a few numbers: the grasp's error, the object's height, loads."""

    def __init__(self, depth: float = 0.05) -> None:
        self.error = 0.0
        target = SimpleNamespace(points=np.array([[0.0, 0.0, -depth]]), fingers=np.array([True, True, False, False, False]),
                                 errors=lambda *_: np.full(4, self.error))
        self.judge = Judge(CONTRACT, target, np.array([[0.0, 0.0, -0.03]]), 0.33)

    def steps(self, count: int, *, error=0.0, z=0.03, load=1.0, table=0.0, force=5.0, x=0.0) -> str | None:
        self.error = error
        sample = Sample(np.array([x, 0.0, z]), np.eye(3), *(None,) * 4, np.full(5, load), np.full(5, load), force, table)
        for _ in range(count):
            for _ in range(4):
                self.judge.tick(sample)
            if outcome := self.judge.step(sample.object_position):
                return outcome
        return None


def test_the_chain_ends_in_success():
    episode = Episode()
    assert episode.steps(11) is None and episode.judge.stage == "A0"
    episode.steps(1)
    assert episode.judge.stage == "A10"
    # The final grasp opens the reach gate; its steps do not count for the next hold.
    episode.steps(12)
    assert episode.judge.stage == "B10" and episode.judge.counts["B10"] == 0
    episode.steps(12)
    assert episode.judge.stage == "11"
    assert episode.steps(12 * len(LIFT_ROWS) - 1, z=0.33) is None
    assert episode.steps(1, z=0.33) == "success"


def test_only_the_lift_counts_survive_a_break():
    episode = Episode()
    episode.steps(11)
    episode.steps(1, load=0.0)
    assert episode.judge.counts["A0"] == 0
    episode.steps(36)
    episode.steps(6, z=0.33)
    episode.steps(5, z=0.33, table=6.0)
    episode.steps(5, z=0.33)
    assert episode.judge.stage == "11" and episode.judge.counts["11"] == 11
    episode.steps(1, z=0.33)
    assert episode.judge.stage == "11.2"


@pytest.mark.parametrize("state, outcome", [({"table": 300.0}, "hand_table_overload"),
                                            ({"force": 300.0}, "hand_object_overload"),
                                            ({"z": -0.006}, "object_out_of_bounds"),
                                            ({"x": 0.6}, "object_out_of_bounds"), ({"error": 1.0}, "time_out"),
                                            ({"z": np.nan}, "solver_fault")])
def test_failures(state, outcome):
    assert Episode().steps(900, **state) == outcome


def test_a_clear_reference_starts_at_the_final_hold():
    episode = Episode(depth=0.02)
    episode.error = 1.0
    episode.judge.begin(Sample(np.array([0.0, 0.0, 0.03]), np.eye(3), *(None,) * 4, np.zeros(5), np.zeros(5), 0.0, 0.0))
    assert episode.judge.stage == "B10"
