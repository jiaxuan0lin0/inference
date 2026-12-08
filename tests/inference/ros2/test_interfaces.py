"""The inference_msgs interfaces build and carry the fixed-size joint vectors the low-level PC expects."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("inference_msgs")

from inference_msgs.action import RunGrasp  # noqa: E402
from inference_msgs.msg import ArmJointTarget, HandMitCommand  # noqa: E402


def test_command_vectors_have_the_robot_sizes():
    assert ArmJointTarget().q_target.shape == (7,) and ArmJointTarget().q_target.dtype == np.float64
    hand = HandMitCommand()
    for name in ("q", "qd", "tau_ff"):
        assert getattr(hand, name).shape == (22,) and getattr(hand, name).dtype == np.float32
    assert RunGrasp.Goal().hand_q_target.shape == (22,)
