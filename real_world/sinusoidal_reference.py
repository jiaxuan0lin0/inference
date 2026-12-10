"""Sinusoidal reference shared by the local controller and the remote policy."""

import math

import numpy as np

AMPLITUDE_RAD = 0.3
FREQUENCY_HZ = 0.2

HOME_CONFIGURATION = [
    -0.00445011,
    -0.7760231,
    0.01329225,
    -2.36948774,
    -0.00709088,
    1.55220795,
    0.77062694,
]


def make_sinusoidal_reference():
    baseline = None
    first_time = None
    index_pip = 7
    peak_angle = math.radians(10)

    def reference(elapsed_time, arm_state, hand_state):
        nonlocal baseline, first_time
        if baseline is None:
            baseline = np.array(hand_state.angles, dtype=float, copy=True)
            first_time = elapsed_time

        omega = math.tau * FREQUENCY_HZ
        phase = omega * elapsed_time
        q = np.array(HOME_CONFIGURATION)
        dq = np.zeros(7)
        q[-1] += AMPLITUDE_RAD * math.sin(phase)
        dq[-1] = AMPLITUDE_RAD * omega * math.cos(phase)

        hand_q = baseline.copy()
        finger_phase = math.tau * (elapsed_time - first_time) / 5.0
        hand_q[index_pip] = peak_angle * (1 - math.cos(finger_phase)) / 2
        return (q, dq), (hand_q, np.zeros(22))

    return reference
