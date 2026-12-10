"""MuJoCo-own physics parameters, as data: set A (the PhysX values mapped 1:1 plus conservative MuJoCo defaults, as the
11-09 sim2sim) and set B (calibrated by evalbench/gates/physics_sysid.py against IsaacLab trajectories and contact forces,
never against success; ``params_B.json`` next to this file once a fit exists).

What is mapped from PhysX (not parameters here): joint frames, masses / COMs / full inertias, armature, hard limits,
joint friction, cooked hulls, material coefficients with PhysX's combine rule, the compliant pad spring (k, d), the table,
the FR3 base pose, gravity, the 240 Hz step. What MuJoCo needs on top (these fields):

* the solver: integrator, cone, impratio, solver, iterations, tolerance, noslip, multi-CCD;
* contacts: condim / torsional friction, which PhysX coefficient a pair uses (``friction_mode``: static | dynamic |
  mean), the rigid-contact solref / solimp, the pad spring's effective mass (MuJoCo's direct solref is mass
  normalized: (-k / m_eff, -d / m_eff)), the margin, and ``rest_offset_gap``: off, MuJoCo's contact acts at zero
  distance; on, at the PhysX rest offsets' sum (r_a + r_b < 0: a small interpenetration at rest, as PhysX);
* joint limits' and joint friction's solref / solimp.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

PARAMS_DIR = Path(__file__).resolve().parent
PHYSICS_DT = 1.0 / 240.0


@dataclass(frozen=True)
class PhysicsParams:
    name: str = "A"
    timestep: float = PHYSICS_DT
    integrator: str = "implicitfast"
    cone: str = "elliptic"
    impratio: float = 10.0
    solver: str = "Newton"
    iterations: int = 100
    ls_iterations: int = 50
    tolerance: float = 1e-8
    noslip_iterations: int = 0
    multiccd: bool = True
    condim: int = 3
    torsional: float = 0.0
    friction_mode: str = "static"
    margin: float = 0.0
    rest_offset_gap: bool = False
    solref_hard: tuple = (2.0 * PHYSICS_DT, 1.0)
    solimp_hard: tuple = (0.95, 0.99, 0.001, 0.5, 2.0)
    elastomer_effective_mass: float = 0.15
    solimp_elastomer: tuple = (0.95, 0.99, 0.001, 0.5, 2.0)
    solref_limit: tuple = (2.0 * PHYSICS_DT, 1.0)
    solimp_limit: tuple = (0.95, 0.99, 0.001, 0.5, 2.0)
    solref_friction: tuple = (2.0 * PHYSICS_DT, 1.0)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def replace(self, **changes) -> "PhysicsParams":
        return dataclasses.replace(self, **{k: tuple(v) if isinstance(v, list) else v for k, v in changes.items()})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, name_or_path: str | Path) -> "PhysicsParams":
        """``"A"``, ``"B"`` (params_B.json of this directory) or a JSON file of fields (unknown fields are errors)."""
        if str(name_or_path) == "A":
            return cls()
        path = PARAMS_DIR / "params_B.json" if str(name_or_path) == "B" else Path(name_or_path)
        values = json.loads(path.read_text())
        return cls().replace(**values)


PARAMS_A = PhysicsParams()

__all__ = ["PARAMS_A", "PHYSICS_DT", "PhysicsParams"]
