"""The fused tracking refinement against FoundationPose-TensorRT's own steps (needs its package and a GPU)."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
postprocessor = pytest.importorskip("foundationpose_tensorrt.postprocessor")
kornia = pytest.importorskip("kornia")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

import trimesh  # noqa: E402
from foundationpose_tensorrt.model import FoundationposeModel  # noqa: E402

from foundationpose_tensorrt.wrapper import FoundationPoseWrapper  # noqa: E402

from inference.perception.refiner import Tracker, TrackingRefiner  # noqa: E402

HEIGHT, WIDTH = 540, 960
K = np.array([[680.0, 0, 481.3], [0, 679.2, 268.4], [0, 0, 1]])


def answer(A, B):
    """A stand-in for the network: a fixed step."""
    return [torch.tensor([[0.11, -0.07, 0.05]], device="cuda"), torch.tensor([[0.3, -0.2, 0.6]], device="cuda")]


@pytest.fixture(scope="module", params=["texture", "vertex colors"])
def model(request) -> FoundationposeModel:
    mesh = trimesh.creation.torus(0.05, 0.02)
    direction = mesh.vertices / np.linalg.norm(mesh.vertices, axis=1, keepdims=True)
    if request.param == "texture":
        from PIL import Image

        image = np.kron(np.random.default_rng(0).integers(40, 255, (16, 16, 3)), np.ones((8, 8, 1))).astype(np.uint8)
        mesh.visual = trimesh.visual.texture.TextureVisuals(
            uv=direction[:, :2] / 2 + 0.5, material=trimesh.visual.material.SimpleMaterial(image=Image.fromarray(image)))
    else:
        mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=(direction * 100 + 128).astype(np.uint8))
    model = object.__new__(FoundationposeModel)
    model.mesh, model.K = mesh, K
    _, model.mesh_tensor, model.diameter, model.model_center = postprocessor.reset_object(
        mesh.vertices, mesh.vertex_normals, mesh)
    model.refiner_engine = SimpleNamespace(forward=answer)
    return model


@pytest.mark.skipif(kornia.__version__ != "0.7.2", reason="the crop's half-pixel shift is kornia 0.7.2's")
@torch.inference_mode()
def test_images_and_pose_are_the_original_ones(model):
    rng = np.random.default_rng(1)
    color = np.kron(rng.integers(0, 255, (54, 96, 3)), np.ones((10, 10, 1))).astype(np.uint8)
    depth = (0.62 + 0.0001 * np.arange(WIDTH) + rng.normal(0, 0.001, (HEIGHT, WIDTH))).astype(np.float32)
    depth[rng.random(depth.shape) < 0.03] = 0
    pose = trimesh.transformations.euler_matrix(0.5, 0.8, -0.3)
    pose[:3, 3] = 0.03, -0.02, 0.6
    pose = torch.tensor(pose, dtype=torch.float32, device="cuda")
    refiner = TrackingRefiner(model, K, (HEIGHT, WIDTH))
    ours = refiner(color, depth, pose, 1)
    filtered = postprocessor.bilateral_filter_depth(torch.tensor(depth, device="cuda"), radius=2)
    points = postprocessor.depth2xyzmap_batch(filtered[None], torch.tensor(K, dtype=torch.float32, device="cuda")[None],
                                              zfar=np.inf)[0]
    data = postprocessor.make_crop_data_batch(
        (160, 160), pose[None], model.mesh, torch.tensor(color, device="cuda").float(), filtered, K, crop_ratio=1.2,
        xyz_map=points, mesh_tensors=model.mesh_tensor, mesh_diameter=model.diameter)
    for image, parts, allowed in ((refiner.images[0], (data.rgbAs, data.xyz_mapAs), 0.005),
                                  (refiner.images[1], (data.rgbBs, data.xyz_mapBs), 0.001)):
        difference = (image[0] - torch.cat(parts, dim=1)[0].permute(1, 2, 0)).abs().amax(-1)
        # The outline's pixels and depth pixels on a rounding boundary may fall to the other side.
        assert (difference > 0.02).float().mean() < allowed
    _, original = model.track_one(color, depth, pose, iteration=1)
    np.testing.assert_allclose(ours, original.reshape(4, 4).cpu().numpy(), atol=2e-6)


@pytest.mark.skipif(kornia.__version__ != "0.7.2", reason="the crop's half-pixel shift is kornia 0.7.2's")
@torch.inference_mode()
def test_tracker_steps_as_the_wrapper_it_replaces(model):
    """Two frames, two refinements each: the poses in the mesh's own frame and the pose each frame starts from."""
    start = trimesh.transformations.euler_matrix(0.5, 0.8, -0.3)
    start[:3, 3] = 0.03, -0.02, 0.6
    color = np.full((HEIGHT, WIDTH, 3), 120, np.uint8)
    depth = np.full((HEIGHT, WIDTH), 0.62, np.float32)
    results = []
    for kind in (Tracker, FoundationPoseWrapper):
        wrapper = object.__new__(kind)
        wrapper.cfg = SimpleNamespace(track_refine_iter=2, downsample_width=None)
        wrapper.camera_intrinsics, wrapper.est, wrapper.poses, wrapper.refiners = K, {"target": model}, {}, {}
        model.tracking_pose = torch.tensor(start, dtype=torch.float32, device="cuda").reshape(1, 4, 4)
        results.append([wrapper.step_scene(color, depth)["target"].copy() for _ in range(2)])
    np.testing.assert_allclose(results[0], results[1], atol=5e-6)
