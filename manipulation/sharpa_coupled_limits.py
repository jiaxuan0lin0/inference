"""Firmware coupled soft limits of the Sharpa side (AA) joints.

The Wave v3.0.11 controller drives each 2-DoF pair (thumb CMC, thumb MCP, finger MCPs) differentially. Its
``getHandConfig`` gives every DIFFERENTIAL_DIFFERENCE (AA) joint a 180-entry table of ``{y_min, y_max}`` [rad], and
``Joint::limitCommand`` clamps that joint's position command to the entry at its partner's (the pair's FE joint)
measured position: ``x = degrees(partner) + 49``; ``x < 0`` uses entry 0, ``x >= 179`` entry 179, otherwise the linear
interpolation between entries ``floor(x)`` and ``floor(x) + 1``; the result is then kept within the AA joint's own soft
range. With ``SharpaMITActionCfg.coupled_side_soft_limits`` (off by default: training uses the scalar limits) these
tables become the side joints' soft (command) range; every hard limit (the PhysX stops) and every other soft range stays
the scalar profile of :mod:`manipulation.sharpa_joint_limits`.

The tables (``assets/sharpa_joint_limits/wave_v3.0.11_coupled_side_tables.json``) are decoded from the released firmware
(``libwave_control_plugin.so``, layout from ``libcontrolmain.a`` ``hand.cpp.o``); see docs/sharpa_joint_limits.md.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch

from .sharpa_hand import SHARPA_JOINT_NAMES

SHARPA_COUPLED_JOINT_LIMIT_PROFILE = "wave_v3.0.11_cmc_soft15_hard25_mcp_min_minus10_coupled_side_v3"
"""Limit profile a checkpoint records when trained with the coupled side soft limits (the scalar profile otherwise)."""
SHARPA_COUPLED_LIMITS_SOURCE = "assets/sharpa_joint_limits/wave_v3.0.11_coupled_side_tables.json"
SHARPA_COUPLED_LIMITS_PATH = Path(__file__).resolve().parents[1] / SHARPA_COUPLED_LIMITS_SOURCE
COUPLED_INDEX_OFFSET_DEG = 49.0
COUPLED_TABLE_ENTRIES = 180


@lru_cache(maxsize=1)
def sharpa_coupled_side_tables() -> dict:
    """The decoded firmware tables, validated: partner / side joint names, ids and 180 ``(y_min, y_max)`` rows each."""
    data = json.loads(SHARPA_COUPLED_LIMITS_PATH.read_text())
    if (data["schema_version"] != 1 or data["firmware_release"] != "v3.0.11" or data["units"] != "rad"
            or data["index_offset_deg"] != COUPLED_INDEX_OFFSET_DEG
            or data["entries_per_table"] != COUPLED_TABLE_ENTRIES):
        raise ValueError("Unsupported Sharpa coupled side-limit tables.")
    for pair in data["pairs"]:
        ids = (SHARPA_JOINT_NAMES.index(pair["partner_joint"]), SHARPA_JOINT_NAMES.index(pair["side_joint"]))
        if ids != (pair["partner_id"], pair["side_id"]):
            raise ValueError(f"Coupled table {pair['key']} does not follow the canonical joint order.")
        entries = pair["entries"]
        if len(entries) != COUPLED_TABLE_ENTRIES or any(not lo <= hi for lo, hi in entries):
            raise ValueError(f"Malformed coupled side-limit table {pair['key']}.")
    return data


def side_limits(partner: torch.Tensor, table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The firmware's table range of each side joint [rad] at its partner's position [rad], before the soft clamp.

    Args:
        partner: Partner (FE) joint positions, shape ``(N, P)``.
        table: Tables of the ``P`` pairs, shape ``(P, 180, 2)``.
    """
    x = (torch.rad2deg(partner) + COUPLED_INDEX_OFFSET_DEG).clamp(0.0, COUPLED_TABLE_ENTRIES - 1.0)
    lower_index = x.floor().long().clamp(max=COUPLED_TABLE_ENTRIES - 2)
    fraction = (x - lower_index.to(x.dtype)).unsqueeze(-1)
    pair = torch.arange(table.shape[0], device=table.device).unsqueeze(0).expand_as(lower_index)
    bounds = table[pair, lower_index] + fraction * (table[pair, lower_index + 1] - table[pair, lower_index])
    return bounds[..., 0], bounds[..., 1]


class CoupledSoftLimits:
    """Soft (command) ranges of a hand at its joint positions: the scalar soft range, with each side joint's range
    replaced by its firmware coupled range at the partner's position, kept within the side joint's scalar soft range."""

    def __init__(self, joint_names: tuple[str, ...], soft_limits: torch.Tensor) -> None:
        names = list(joint_names)
        if tuple(soft_limits.shape) != (len(names), 2):
            raise ValueError("The scalar soft limits need one (lower, upper) pair per hand joint.")
        pairs = sharpa_coupled_side_tables()["pairs"]
        device = soft_limits.device
        self.partner = torch.tensor([names.index(p["partner_joint"]) for p in pairs], device=device)
        self.side = torch.tensor([names.index(p["side_joint"]) for p in pairs], device=device)
        self.table = torch.tensor([p["entries"] for p in pairs], dtype=soft_limits.dtype, device=device)
        self.soft = soft_limits.clone()

    def side_bounds(self, joint_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Coupled soft range of the side joints at these joint positions ``(N, J)``; each bound ``(N, P)``."""
        lower, upper = side_limits(joint_pos[:, self.partner], self.table)
        return torch.maximum(lower, self.soft[self.side, 0]), torch.minimum(upper, self.soft[self.side, 1])

    def limits(self, joint_pos: torch.Tensor) -> torch.Tensor:
        """Soft (command) ranges of every hand joint at these joint positions, ``(N, J, 2)``."""
        out = self.soft.unsqueeze(0).expand(joint_pos.shape[0], -1, -1).clone()
        lower, upper = self.side_bounds(joint_pos)
        out[:, self.side, 0] = lower
        out[:, self.side, 1] = upper
        return out

    def clamp_sides(self, target: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor:
        """A copy of joint targets with each side joint clamped to its coupled range at the given joint positions."""
        lower, upper = self.side_bounds(joint_pos)
        out = target.clone()
        out[:, self.side] = torch.minimum(torch.maximum(target[:, self.side], lower), upper)
        return out

    def clip(self, command: torch.Tensor) -> torch.Tensor:
        """Clip joint commands into the soft ranges they define themselves: the scalar range first, then each side
        joint into its coupled range at the clipped partner command (the partners are not side joints)."""
        clipped = torch.minimum(torch.maximum(command, self.soft[:, 0]), self.soft[:, 1])
        return self.clamp_sides(clipped, clipped)


def sharpa_coupled_limits_contract() -> dict:
    """Checkpoint-contract record of the coupled soft limits."""
    data = sharpa_coupled_side_tables()
    return {"kind": "firmware_coupled_side_soft_limits", "source": SHARPA_COUPLED_LIMITS_SOURCE,
            "sha256": hashlib.sha256(SHARPA_COUPLED_LIMITS_PATH.read_bytes()).hexdigest(),
            "firmware_release": data["firmware_release"], "source_plugin_sha256": data["source_plugin_sha256"],
            "pairs": [[p["partner_joint"], p["side_joint"]] for p in data["pairs"]],
            "index": "degrees(measured partner) + 49, 1 deg per entry, 180 entries, linear, ends held",
            "applies_to": "side joints' soft range: the control-step target clamp and the target sent every physics step"}
