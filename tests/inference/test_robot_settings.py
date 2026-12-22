"""The exported robot settings are the trained ones.

The hand's MIT gains the exporter reads from the robot asset reproduce the checkpoint's recorded feed-forward increment
Kp s for every joint (the gains, their per-degree conversion and the joint order), and every value whose stated source
is a contract key equals the contract's record there (the IPC configures what the policy was trained with).
"""
from __future__ import annotations

import os
import re

import numpy as np
import pytest

pytest.importorskip("isaaclab")  # the exporter imports the training code
from inference.runtime.checkpoint import read_checkpoint  # noqa: E402
from inference.tools.export_robot_settings import checkpoint_name, robot_settings  # noqa: E402

CHECKPOINT = os.environ.get("FG_INFERENCE_CHECKPOINT")
CONTRACT_SOURCE = re.compile(r"^contract:([\w.]+)(?:; .*)?$")
pytestmark = pytest.mark.skipif(CHECKPOINT is None, reason="set FG_INFERENCE_CHECKPOINT to the deployed model_<N>.pt")


@pytest.fixture(scope="module")
def exported():
    _, contract = read_checkpoint(CHECKPOINT)
    return robot_settings(CHECKPOINT), contract


def test_hand_gains_reproduce_the_recorded_feedforward_increment(exported):
    hand = exported[0]["sharpa"]
    increment = np.multiply(hand["mit_kp_nm_rad"], hand["position_increment_rad"])
    np.testing.assert_allclose(increment, hand["feedforward_increment_nm"], rtol=1e-6, atol=0.0)


def test_contract_sourced_values_equal_the_contract(exported):
    settings, contract = exported
    checked = 0
    for key, source in settings["sources"].items():
        match = CONTRACT_SOURCE.match(source)
        if match is None:
            continue
        value = settings
        for part in key.split("."):
            value = value[part]
        recorded = contract
        for part in match.group(1).split("."):
            recorded = recorded[part]
        assert value == recorded, key
        checked += 1
    assert checked >= 50


def test_provenance_names_the_checkpoint_by_run_and_file():
    assert checkpoint_name("/data/run/runs/aot/2026-12-21_aot/model_5.pt") == "run/model_5.pt"
    assert checkpoint_name("/data/run/model_5.pt") == "run/model_5.pt"
