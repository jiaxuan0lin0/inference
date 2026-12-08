"""Hand keypoints that query the object's local shape field, in the link frames of the simulated (USD) Sharpa hand.

The agreed 18 (+1 optional) keypoints of object_shape_v2_local are (link, offset) pairs in the link frames of
Dexonomy's ``right.xml``. Every non-palm link frame of that file is the USD link frame turned 180 degrees about its
x axis (same origin, y and z reversed); the palm frame ``right_hand_C_MC`` is the same. Evidence (2026-11-09,
logs/pointcloud_20261108/v2_local of the point-cloud worktree):

* USD links (PhysX after ``sim.forward``) equal MuJoCo FK of the vendor MJCF ``right_sharpa_wave.xml`` to 0.001 mm
  over 64 joint configurations (22 contact links);
* the bundle's own ``final_keypoints.py`` rerun on the vendor MJCF picks the same points (same grasps, contacts and
  coverage) with offsets ``(x, -y, -z)`` on every non-palm link (residual <= 0.1 mm, k-means rounding) and identical
  palm offsets.

Applying the ``right.xml`` offsets to the USD links unconverted puts 15 of the 18 points 15-36 mm away, on the other
side of their link.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from manipulation.robots import SHARPA_PALM_BODY_NAME

KEYPOINT_ASSET_DIR = Path(__file__).resolve().parents[4] / "assets" / "sharpa_hand_keypoints"
DEXONOMY_KEYPOINTS_PATH = KEYPOINT_ASSET_DIR / "hand_keypoints_dexonomy_right_xml.json"
USD_KEYPOINTS_PATH = KEYPOINT_ASSET_DIR / "hand_keypoints_usd.json"

DEXONOMY_TO_USD_FINGER_LINK = np.diag([1.0, -1.0, -1.0])
"""Rotation taking an offset in a non-palm Dexonomy ``right.xml`` link frame to the same USD link frame."""


def usd_offset(link: str, offset_dexonomy_m) -> list[float]:
    """The USD link-frame offset of a point given in the Dexonomy ``right.xml`` frame of the same link."""
    offset = np.asarray(offset_dexonomy_m, dtype=np.float64)
    if offset.shape != (3,):
        raise ValueError(f"{link}: an offset has 3 coordinates, got {offset.shape}.")
    return (offset if link == SHARPA_PALM_BODY_NAME else DEXONOMY_TO_USD_FINGER_LINK @ offset).tolist()


def usd_keypoint_file(source: dict) -> dict:
    """The USD-frame keypoint file of a Dexonomy-frame one (same points, names, links and order)."""
    def convert(points):
        return [{"name": p["name"], "link": p["link"], "offset_link_m": usd_offset(p["link"], p["offset_link_m"])}
                for p in points]

    return {
        "description": "hand keypoints that query the object's local shape field; offsets in the link frames of the "
                       "simulated (USD) Sharpa hand = the vendor MJCF right_sharpa_wave.xml",
        "frame_conversion": "from Dexonomy right.xml link frames: (x, -y, -z) on every link except right_hand_C_MC "
                            "(180 deg about the link x axis), palm unchanged; see shape/keypoints.py",
        "source": {name: source[name] for name in ("description", "coverage_radius_m", "grasps", "contacts",
                                                   "coverage")},
        "keypoints": convert(source["keypoints"]),
        "optional": convert(source.get("optional", [])),
    }


def load_hand_keypoints(path: str | Path = USD_KEYPOINTS_PATH, *, optional: bool = False
                        ) -> tuple[list[str], list[str], np.ndarray]:
    """Names, links and USD link-frame offsets (K, 3), metres, of the keypoints (plus the optional ones)."""
    content = json.loads(Path(path).read_text())
    points = content["keypoints"] + (content.get("optional", []) if optional else [])
    return ([p["name"] for p in points], [p["link"] for p in points],
            np.asarray([p["offset_link_m"] for p in points], dtype=np.float64))


__all__ = [
    "DEXONOMY_KEYPOINTS_PATH",
    "DEXONOMY_TO_USD_FINGER_LINK",
    "USD_KEYPOINTS_PATH",
    "load_hand_keypoints",
    "usd_keypoint_file",
    "usd_offset",
]
