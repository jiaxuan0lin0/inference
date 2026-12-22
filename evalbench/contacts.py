"""The training's contact law on MuJoCo's contacts, applied between collision and constraint assembly.

As the kernels of ``manipulation/physics/newton`` (pair_friction.py, pad_compliance.py) for one world:

* friction: the pair table's coefficient of the two surface classes times the material-weighted mean of their
  randomization factors; torsion through a patch radius, which for a pad grows with the pad's compression;
* a distal shell hull touched under the pad (the finger's coverage map) counts as the pad;
* a pad's contacts on one counterpart class form one patch: one spring ``ke`` / ``kd`` on its deepest penetration, split
  over its points.
"""
from __future__ import annotations

import numpy as np

from .scene import PAD, Scene

MINIMUM_FRICTION = 1.0e-5
CLASSES = 6


class ContactLaw:
    """``factors`` (6,) the friction factor of each surface class, ``pad_scale`` the pads' stiffness factor."""

    def __init__(self, scene: Scene, factors: np.ndarray, pad_scale: float) -> None:
        self.scene, law = scene, scene.law
        self.factors = np.asarray(factors, dtype=float)
        self.ke, self.kd = law["pad_ke"][0] * pad_scale, law["pad_kd"][0]
        self.inverse_weight = scene.model.body_invweight0[:, 0]

    def _covered(self, data, geom: np.ndarray, point: np.ndarray) -> np.ndarray:
        """Whether ``point`` (world) on a distal shell hull lies under its finger's pad."""
        law, finger = self.scene.law, self.scene.geom_cover[geom]
        body = self.scene.model.geom_bodyid[geom]
        local = np.einsum("nji,nj->ni", data.xmat[body].reshape(-1, 3, 3), point - data.xpos[body])
        u, v, height = np.einsum("nij,nj->ni", law["cover_frame"][finger], local - law["cover_origin"][finger]).T
        cell = np.floor((np.stack((u, v), -1) - law["cover_lower"][finger]) / law["cover_cell"][finger, None]).astype(int)
        size = law["cover_floor"].shape[1]
        inside = ((cell >= 0) & (cell < size)).all(-1)
        i, j = np.clip(cell, 0, size - 1).T
        return inside & (height >= law["cover_floor"][finger, i, j])

    def apply(self, data) -> None:
        """Write friction and pad compliance into ``data.contact``."""
        if not data.ncon:
            return
        scene, law, contact = self.scene, self.scene.law, data.contact
        geoms, distance = np.array(contact.geom), np.array(contact.dist)
        classes = scene.geom_class[geoms]
        surface = classes.copy()
        cover = scene.geom_cover[geoms] >= 0
        if cover.any():
            offset = 0.5 * distance[:, None] * contact.frame[:, :3]
            points = np.stack((contact.pos - offset, contact.pos + offset), 1)
            rows, sides = np.nonzero(cover)
            under = self._covered(data, geoms[rows, sides], points[rows, sides])
            surface[rows[under], sides[under]] = PAD
        judged = (classes >= 0).all(-1)
        a, b = np.where(judged[:, None], surface, 0).T
        weight_a, weight_b = law["class_material"][a], law["class_material"][b]
        mu = law["pair_mu"][a, b] * (weight_a * self.factors[a] + weight_b * self.factors[b]) / (weight_a + weight_b)
        radius = law["torsion_table"][a, b].astype(float)

        # Pad patches: per (finger, counterpart class) the sum and the maximum of the penetration depths.
        pad = scene.geom_pad[geoms]
        depth = np.clip(-distance, 0.0, 1.0)
        side = np.where(pad[:, 0] >= 0, 0, 1)
        index = np.arange(len(side))
        finger = pad[index, side]
        patch = finger * (CLASSES + 1) + classes[index, 1 - side] + 1
        soft = finger >= 0
        total, deepest = np.zeros(5 * (CLASSES + 1)), np.zeros(5 * (CLASSES + 1))
        np.add.at(total, patch[soft], depth[soft])
        np.maximum.at(deepest, patch[soft], depth[soft])

        # The pads' torsional radius from the patch's compression, a covered shell's from its pad's patch.
        pad_side = np.where(a == PAD, 0, 1)
        torsion_finger = np.maximum(pad, scene.geom_cover[geoms])[index, pad_side]
        torsion = judged & ((a == PAD) | (b == PAD)) & (torsion_finger >= 0)
        if torsion.any():
            exponent, low, high = law["torsion_law"]
            key = torsion_finger * (CLASSES + 1) + classes[index, 1 - pad_side] + 1
            compression = deepest[key[torsion]]
            radius[torsion] = np.clip(law["torsion_gain"][torsion_finger[torsion]] * compression ** exponent, low, high)
        contact.friction[judged, 0] = contact.friction[judged, 1] = mu[judged]
        contact.friction[judged, 2] = np.maximum(mu * radius, MINIMUM_FRICTION)[judged]

        if soft.any():
            rows = np.flatnonzero(soft)
            share = np.where(total[patch[rows]] > 0, deepest[patch[rows]] / np.maximum(total[patch[rows]], 1e-30), 1.0)
            weight = self.inverse_weight[scene.model.geom_bodyid[geoms[rows]]].sum(-1)
            limit = contact.solimp[rows, 1]
            gain = 1.0 - limit
            critical = 1.0 / np.sqrt(np.maximum(self.ke[finger[rows]] * share * weight * gain, 1e-12))
            time = 2.0 / np.maximum(self.kd[finger[rows]] * share * weight * np.sqrt(gain * (limit + gain)), 1e-12)
            time = np.maximum(time, 2.0 * scene.model.opt.timestep)
            contact.solref[rows] = np.stack((time, critical / time), -1)


__all__ = ["ContactLaw"]
