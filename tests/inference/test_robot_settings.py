"""The exported robot settings are the trained ones.

The hand's MIT gains the exporter reads from the robot asset reproduce the checkpoint's recorded feed-forward increment
Kp s for every joint (the gains, their per-degree conversion and the joint order), and every value whose stated source
is a contract key equals the contract's record there (the IPC configures what the policy was trained with).
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pytest

from inference.runtime.checkpoint import read_checkpoint
from inference.tools.export_robot_settings import robot_settings

CHECKPOINT = Path(os.environ.get(
    "FG_INFERENCE_CHECKPOINT",
    "/home/scc/pb24261876/ws/functional_grasping_lstm_sapg_coupled_20261107/logs/coupled_20261107/"
    "aot_fr3_cumhold_main_r3/runs/aot/2026-12-11_22-21-03_aot/model_6000.pt"))
CONTRACT_SOURCE = re.compile(r"^contract:([\w.]+)(?:; .*)?$")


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


def test_provenance_names_the_checkpoint_by_run_and_file(exported):
    run = CHECKPOINT.parts[CHECKPOINT.parts.index("runs") - 1]
    assert exported[0]["provenance"]["checkpoint"] == f"{run}/{CHECKPOINT.name}"
