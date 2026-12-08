"""Stand-ins for the lab's services and the grasp-target generator in the onboarding test (test_onboard_node.py).

The recognizer finds the object as the image's non-black pixels; the reconstructor returns a fixed mesh file and pose.
The generator stand-in (:data:`GENERATOR`, written as an executable script) answers generate_targets' command line
(``<python> -m inference.grasp_target.generate_targets --mesh .. --output DIR ..``): by its ``mode`` file it writes
``DIR/targets.npz`` with three rows or none, or exits 3, and records its arguments and PYTHONPATH in ``DIR/call.json``.
"""

from __future__ import annotations

import numpy as np

from inference.perception.services import Detection, Reconstruction


class Recognizer:
    def __init__(self, name: str):
        self.name = name

    def recognize(self, rgb: np.ndarray) -> list[Detection]:
        mask = rgb.max(axis=-1) > 0
        v, u = np.nonzero(mask)
        box = np.array([u.min(), v.min(), u.max(), v.max()], dtype=float)
        return [Detection(name=self.name, box_xyxy=box, score=0.9, mask=mask)]


class Reconstructor:
    def __init__(self, mesh_path: str, pose_base: list[float]):
        self.mesh_path = mesh_path
        self.pose_base = np.asarray(pose_base, dtype=float)

    def reconstruct(self, views) -> Reconstruction:
        return Reconstruction(mesh_path=self.mesh_path, texture_path=None, pose_base=self.pose_base)


GENERATOR = '''#!{python}
import json, os, sys
from pathlib import Path
import numpy as np

arguments = sys.argv[1:]
options = dict(zip(arguments[2::2], arguments[3::2]))
output = Path(options["--output"])
output.mkdir(parents=True, exist_ok=True)
(output / "call.json").write_text(json.dumps({{"arguments": arguments, "pythonpath": os.environ.get("PYTHONPATH")}}))
mode = Path("{mode}").read_text().strip()
if mode == "fail":
    sys.exit(3)
rows = 3 if mode == "ok" else 0
np.savez(output / "targets.npz", hand_qpos_grasp_rad=np.zeros((rows, 22), np.float32))
'''
