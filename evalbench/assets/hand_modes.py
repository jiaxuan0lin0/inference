"""The Sharpa hand's two actuation modes (the user 2026-12-01): ``mit`` - the official MIT-mode hand the RL policy was
trained with (q* and tau_ff) - and ``angle`` - the official angle (position) mode hand every other method drives, as
the real hand's angle mode: q* only, no feed-forward. Both are the IsaacLab IdealPD actuator on the robot side
(evalbench/control/hand.py), each with its own USD's data.

Per mode and hand joint: the drive's ``stiffness`` / ``damping`` [N m / rad, N m s / rad], the ``effort_limit`` [N m]
(the actuator's clip), the joint ``armature`` [kg m^2] and the joint ``friction`` (MuJoCo ``frictionloss`` [N m]).
``mit`` is the static export's own (the IsaacLab scene's resolved ``sharpa_hand`` IdealPD group and joint data; its
resolved friction effort is 0). ``angle`` comes from this module's JSON (``DEFAULT_PATH``), made from the official
angle-mode USD (the user 2026-12-01: "以官方为准", the USD's Kp, Kd, torque limits, armature and joint friction) the way
IsaacLab resolves the MIT one::

    <python with usd-core, e.g. ws/env_mujoco4> -m evalbench.assets.hand_modes --static <export>/static.pt \
        [--angle-usd <right_sharpa_wave.usda>] [--mit-usd <sharpa_floating_rubber.usda>] [--out <json>]

The path: the composed USD's angular drive stiffness / damping per degree x 180 / pi, the drive's max force as the
effort limit, the joint's ``physxJoint:armature``, and ``physxJoint:jointFriction`` as the joint friction torque [N m]
(the user's decision). Its PhysX semantics differ: the PhysX schema of this Isaac Sim (6.0.1, units_db) declares
``physxJoint:jointFriction`` dimensionless, and the training scene's PhysX holds the MIT USD's values in the legacy
friction COEFFICIENT channel (``get_dof_friction_coefficients``: resisting effort <= coefficient x the joint's
transmitted spatial force) with the effort-based friction (``get_dof_friction_properties``, IsaacLab's
``joint_friction_coeff``) 0 - MuJoCo has no load-proportional joint friction, so the angle hand takes the authored value
as a constant Coulomb torque (static = dynamic). The MIT hand carries no joint friction: PhysX (5.9 GPU articulation)
takes that transmitted force from its forward dynamics before the solve, and with the training's
``enable_external_forces_every_iteration`` gravity and the applied joint efforts are left out of that pass - only the
velocity-product forces load the joints, so the friction is negligible (measured 2026-12-01 with
evalbench/gates/physics_hand_friction.py: the USD's coefficients vs 0, same scripts, bitwise-deterministic PhysX -
free-motion tracking 10.74 vs 10.71 mrad RMS, static hold errors equal to 1 urad even at 10 x the coefficients; with
the flag off the same coefficients raise the tracking error to 15.7 mrad and the mean hand torque from 0.016 to 0.050
N m). In the MuJoCo replay gates the velocity-product friction changed nothing beyond a 1e-3 N m perturbation's noise,
and the gravity-and-effort-loaded reading doubled the hand joints' divergence from IsaacLab. The MIT USD read the
same way is checked against the static export's group and armature: the conversion reproduces IsaacLab's. A new hand
or robot model: re-export and point ``hand_modes`` (the stacks' keyword) at the new JSON.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HAND_MODES = ("mit", "angle")
DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "sharpa_hand_modes.json"
_ROOT = Path(__file__).resolve().parents[2] / "assets"
ANGLE_USD = _ROOT / "sharpa_wave" / "wave_01" / "right_sharpa_wave" / "right_sharpa_wave.usda"
MIT_USD = _ROOT / "sharpa_floating" / "sharpa_floating_rubber.usda"
FIELDS = ("stiffness", "damping", "effort_limit", "armature", "friction")
MIT_CHECKED = ("stiffness", "damping", "effort_limit", "armature")


def read_drives(usd_path: str | Path) -> dict:
    """Per hand joint (SHARPA_JOINT_NAMES order) the composed USD's drive and joint data as IsaacLab resolves them
    (module docstring): ``FIELDS``, ``friction`` the authored ``physxJoint:jointFriction``."""
    from pxr import Usd

    from manipulation.sharpa_hand import SHARPA_JOINT_NAMES

    stage = Usd.Stage.Open(str(usd_path))
    joints = {prim.GetName(): prim for prim in stage.Traverse()
              if prim.GetTypeName() == "PhysicsRevoluteJoint" and prim.GetName() in SHARPA_JOINT_NAMES}
    missing = [n for n in SHARPA_JOINT_NAMES if n not in joints]
    if missing:
        raise KeyError(f"{usd_path}: no revolute joints {missing}.")
    value = lambda name, attribute: float(joints[name].GetAttribute(attribute).Get())  # noqa: E731
    per_degree = 180.0 / math.pi
    rows = {"stiffness": ("drive:angular:physics:stiffness", per_degree),
            "damping": ("drive:angular:physics:damping", per_degree),
            "effort_limit": ("drive:angular:physics:maxForce", 1.0), "armature": ("physxJoint:armature", 1.0),
            "friction": ("physxJoint:jointFriction", 1.0)}
    return {k: np.array([value(n, a) * f for n in SHARPA_JOINT_NAMES]) for k, (a, f) in rows.items()}


def static_mit(static: dict) -> dict:
    """The static export's MIT hand (canonical order): its ``sharpa_hand`` group's stiffness / damping / effort limit
    and the joint data's armature and friction (the resolved static friction effort)."""
    from manipulation.sharpa_hand import SHARPA_JOINT_NAMES

    names = list(SHARPA_JOINT_NAMES)
    robot = static["robot"]
    group = [g for g in robot["actuators"].values() if set(names) <= set(g["joint_names"])][0]
    order = [list(group["joint_names"]).index(n) for n in names]
    joint_order = [list(robot["joint_names"]).index(n) for n in names]
    row = lambda value, idx: np.asarray(value, np.float64).reshape(-1)[idx]  # noqa: E731
    data = robot["data"]
    return {"stiffness": row(group["stiffness"], order), "damping": row(group["damping"], order),
            "effort_limit": row(group["effort_limit"], order), "armature": row(data["joint_armature"], joint_order),
            "friction": row(data["joint_friction_coeff"], joint_order)}


def load(path: str | Path = DEFAULT_PATH) -> dict:
    """The JSON's angle mode as (22,) arrays (canonical order)."""
    payload = json.loads(Path(path).read_text())
    return {k: np.asarray(payload["angle"][k], np.float64) for k in FIELDS}


def main() -> int:
    import torch

    from manipulation.sharpa_hand import SHARPA_JOINT_NAMES

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--static", type=Path, required=True, help="the static export (the MIT hand's check)")
    p.add_argument("--angle-usd", type=Path, default=ANGLE_USD)
    p.add_argument("--mit-usd", type=Path, default=MIT_USD)
    p.add_argument("--out", type=Path, default=DEFAULT_PATH)
    args = p.parse_args()
    reference = static_mit(torch.load(args.static, weights_only=False))
    mit = read_drives(args.mit_usd)
    check = {k: float(np.abs(mit[k] - reference[k]).max() / max(np.abs(reference[k]).max(), 1e-12))
             for k in MIT_CHECKED}
    if max(check.values()) > 1e-5:
        raise SystemExit(f"The MIT USD read this way differs from the static export (relative max {check}).")
    angle = read_drives(args.angle_usd)
    payload = {"joint_names": list(SHARPA_JOINT_NAMES), "angle": {k: angle[k].tolist() for k in FIELDS},
               "sources": {"angle": str(args.angle_usd), "mit": str(args.mit_usd), "static": str(args.static)},
               "conversion": "stiffness, damping x 180/pi (per degree -> per radian); effort_limit = drive maxForce; "
                             "armature as authored; friction = physxJoint:jointFriction as a Coulomb torque [N m] "
                             "(MuJoCo frictionloss; PhysX holds it as a dimensionless legacy coefficient)",
               "mit_check_relative_max": check}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({"out": str(args.out), "mit_check_relative_max": check,
                      "angle_stiffness_range": [float(angle["stiffness"].min()), float(angle["stiffness"].max())],
                      "angle_friction": sorted(set(np.round(angle["friction"], 6).tolist()))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
