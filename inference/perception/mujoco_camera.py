"""Place and render the L515 color optical camera in MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .sam3d import validate_transform


@dataclass(frozen=True)
class ColorIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])


_DEFAULT_FOCAL_PX = 180 / np.tan(np.deg2rad(43.4 / 2))
DEFAULT_COLOR_INTRINSICS = ColorIntrinsics(640, 360, _DEFAULT_FOCAL_PX, _DEFAULT_FOCAL_PX, 319.5, 179.5)
RGBD_CAMERA = "rgbd"


def load_sim_camera(path: Path) -> tuple[np.ndarray, ColorIntrinsics]:
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or config.get("T_base_camera") is None:
        raise ValueError("Set T_base_camera to the L515 optical-to-FR3-base transform in meters")
    transform = np.asarray(config["T_base_camera"], dtype=np.float64)
    validate_transform(transform, "T_base_camera")

    color = config.get("color_intrinsics")
    if color is None:
        return transform, DEFAULT_COLOR_INTRINSICS
    if not isinstance(color, dict):
        raise ValueError("color_intrinsics must contain width, height, fx, fy, cx, and cy")
    width, height = color.get("width"), color.get("height")
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError("color_intrinsics width and height must be positive integers")
    try:
        fx, fy, cx, cy = (float(color[key]) for key in ("fx", "fy", "cx", "cy"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("color_intrinsics must contain numeric fx, fy, cx, and cy") from exc
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError("color_intrinsics must be finite with positive fx and fy")
    return transform, ColorIntrinsics(width, height, fx, fy, cx, cy)


def add_rgbd_camera(spec: mujoco.MjSpec, transform: np.ndarray, color: ColorIntrinsics) -> None:
    # OpenCV points down and forward on +Y and +Z. MuJoCo points up and backward.
    orientation = transform[:3, :3] @ np.diag([1, -1, -1])
    width, height = color.width, color.height
    # A common sensor-unit scale preserves the focal ratios. Convert the OpenCV
    # principal point to a center-relative offset in MuJoCo's camera axes.
    sensor_unit = 1e-5
    principal_offset = np.array([(width - 1) / 2 - color.cx, color.cy - (height - 1) / 2])
    spec.worldbody.add_camera(
        name=RGBD_CAMERA, pos=transform[:3, 3], quat=Rotation.from_matrix(orientation).as_quat(scalar_first=True),
        resolution=[width, height], sensor_size=np.array([width, height]) * sensor_unit,
        focal_length=np.array([color.fx, color.fy]) * sensor_unit, principal_length=principal_offset * sensor_unit,
    )
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, width)
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, height)


def rgbd_scene_option() -> mujoco.MjvOption:
    option = mujoco.MjvOption()
    option.geomgroup[3:5] = 0
    return option
