"""The robot's view for the tracker: URDF kinematics, surface coverage and the joint states by stamp."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from inference.perception.fp_live import load_calibration
from inference.core import nearest_depth
from inference.perception.fp_tracking import STRIDE, robot_depth
from inference.perception.robot_view import ROOT, URDF, RobotModel, RobotObserver, RobotStates, RobotView


@pytest.fixture(scope="module")
def model() -> RobotModel:
    return RobotModel()


def test_link_poses_match_mujoco_kinematics_of_the_urdf(model):
    robot = ET.parse(URDF).getroot()
    names = [link.get("name") for link in robot.findall("link")]
    for link in robot.findall("link"):
        for geometry in link.findall("visual") + link.findall("collision"):
            link.remove(geometry)
    reference = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    data = mujoco.MjData(reference)
    assert reference.nq == len(model.joint_names) == 29
    rng = np.random.default_rng(0)
    for _ in range(5):
        q = rng.uniform(reference.jnt_range[:, 0], reference.jnt_range[:, 1])
        for name, value in zip(model.joint_names, q):
            data.qpos[reference.joint(name).qposadr] = value
        mujoco.mj_kinematics(reference, data)
        poses = model.link_poses(q)
        for body in range(1, reference.nbody):  # MuJoCo fuses the fixed links into their parents.
            pose = poses[names.index(reference.body(body).name)]
            np.testing.assert_allclose(pose[:3, 3], data.xpos[body], atol=1e-12)
            np.testing.assert_allclose(pose[:3, :3], data.xmat[body].reshape(3, 3), atol=1e-12)


def test_widened_surface_points_leave_no_holes_in_the_robot_silhouette(model):
    """With the calibrated camera, over arm and hand poses around the start: every grid cell that a sampling ten times
    denser reaches is covered, at a depth that is not behind the robot's."""
    dense = RobotModel(spacing_m=0.0015, arm_spacing_m=0.0015)
    T_camera_base = np.linalg.inv(load_calibration(str(ROOT / "inference/l515_camera.yaml")))
    K = np.array([[685.0, 0, 480], [0, 685.0, 270], [0, 0, 1]])
    depth = np.zeros((540, 960))
    rng = np.random.default_rng(0)
    home = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])
    cells = behind = 0
    for _ in range(12):
        q = np.r_[home + rng.uniform(-0.5, 0.5, 7), rng.uniform(0.0, 1.0, 22)]
        widened = robot_depth(RobotView(model.surface(T_camera_base @ model.link_poses(q)), np.eye(4)), K, depth)
        reference = nearest_depth(dense.surface(T_camera_base @ dense.link_poses(q)), K, STRIDE, widened.shape)
        seen = np.isfinite(reference)
        assert np.all(np.isfinite(widened[seen]))
        cells += np.count_nonzero(seen)
        behind += np.count_nonzero(widened[seen] > reference[seen] + 0.01)
    assert cells > 10000 and behind <= 1e-3 * cells


def test_states_interpolate_between_stamps_and_do_not_bridge_gaps():
    states = RobotStates(gap_max_s=0.1, hold_max_s=0.03)
    for stamp, value in ((10.0, 0.0), (10.02, 0.2), (10.5, 5.0)):
        states.add(stamp, np.full(29, value))
    np.testing.assert_allclose(states.at(10.015), 0.15)
    np.testing.assert_allclose(states.at(10.52), 5.0)
    assert states.at(9.9) is None and states.at(10.2) is None and states.at(10.54) is None


def test_observer_places_the_flange_in_the_camera_frame(model):
    states = RobotStates()
    q = np.r_[[0.0, -0.4, 0.0, -2.2, 0.0, 1.9, 0.8], np.zeros(22)]
    states.add(1.0, q)
    T_base_camera = np.eye(4)
    T_base_camera[:3, 3] = [1.0, 0.2, 0.4]
    view = RobotObserver(model, T_base_camera, states)(1.0)
    np.testing.assert_allclose(view.hand[:3, 3], model.link_poses(q)[model.hand_base, :3, 3] - [1.0, 0.2, 0.4])
    assert view.points.shape == model.points.shape and RobotObserver(model, T_base_camera, states)(2.0) is None
