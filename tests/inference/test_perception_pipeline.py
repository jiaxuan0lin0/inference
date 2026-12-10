"""The lab's perception wire formats and the RGB-D onboarding entry point."""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import pickle
import sys
from threading import Thread

import numpy as np
from PIL import Image
import pytest
import trimesh

from inference.perception import onboard, sam3d
from inference.perception._http import encode_bytes
from inference.perception.services import RGBDView


def test_sam3d_uses_measured_mask_and_composes_camera_pose(monkeypatch, tmp_path):
    scene = trimesh.Scene()
    offset = np.eye(4)
    offset[0, 3] = 2
    scene.add_geometry(trimesh.creation.box(extents=[1, 2, 3]), transform=offset)
    view_pose = np.eye(4)
    view_pose[:3, 3] = [10, 20, 30]
    rgb = np.full((2, 2, 3), [30, 20, 10], dtype=np.uint8)
    views = [
        RGBDView(rgb * 0, np.zeros((2, 2)), np.eye(3), np.eye(4), np.ones((2, 2), bool), 0),
        RGBDView(rgb, np.array([[1, 0], [np.nan, 2]]), np.eye(3), view_pose, np.ones((2, 2), bool), 1),
    ]

    def post(url, payload, timeout):
        assert url == "http://sam3d/sam3d_query" and timeout == 42
        png = Image.open(BytesIO(base64.b64decode(payload["rgb_image"])))
        assert png.getpixel((0, 0)) == (30, 20, 10)
        mask = np.frombuffer(base64.b64decode(payload["mask"]), dtype=np.uint8).reshape(2, 2)
        np.testing.assert_array_equal(mask, [[1, 0], [0, 1]])
        points = np.frombuffer(base64.b64decode(payload["point_map"]), dtype="<f4").reshape(2, 2, 3)
        assert (points[:, :, 2] > 0).all()
        np.testing.assert_array_equal(points[1, 1], [-2, -2, 2])
        return {
            "glb": encode_bytes(scene.export(file_type="glb")), "scale": [2, 3, 4],
            "quat": [2**-.5, 0, 0, 2**-.5], "translation": [1, 2, 3],
        }

    monkeypatch.setattr(sam3d, "post_json", post)
    client = sam3d.SAM3DReconstructor("http://sam3d/sam3d_query", tmp_path, timeout=42)
    reconstruction = client.reconstruct(views)
    mesh = trimesh.load(reconstruction.mesh_path, force="mesh")
    np.testing.assert_allclose(mesh.extents, [2, 8, 9])
    np.testing.assert_allclose(mesh.centroid, [4, 0, 0], atol=1e-12)
    np.testing.assert_allclose(reconstruction.pose_base[:3], [9, 18, 33])
    pose = sam3d.sam3d_camera_pose({"quat": [2**-.5, 0, 0, 2**-.5], "translation": [1, 2, 3]})
    np.testing.assert_allclose(pose[:3, :3] @ [2, 8, 9] + pose[:3, 3], [8, 0, 11], atol=1e-12)
    with pytest.raises(ValueError, match="no valid depth"):
        client.reconstruct(views[:1])


def test_decimation_preserves_metric_extents():
    mesh = trimesh.creation.icosphere(subdivisions=4, radius=0.5)
    reduced = sam3d.decode_mesh(encode_bytes(mesh.export(file_type="glb")), [2], target_faces=1000)
    assert len(reduced.faces) <= 1000
    np.testing.assert_allclose(reduced.extents, [2, 2, 2], atol=0.03)


def test_onboarding_over_http_with_legacy_snapshot(monkeypatch, tmp_path):
    size = 96
    v, u = np.indices((size, size))
    mask = (np.abs(u - 48) <= 11) & (np.abs(v - 48) <= 10)
    depth = np.where(mask, 0.58, 0).astype(np.float32)
    depth[48, 48] = np.nan
    rgb_bgr = np.full((size, size, 3), [10, 20, 30], dtype=np.uint8)
    K = np.array([[100, 0, 48], [0, 100, 48], [0, 0, 1]])
    map_from_base = np.eye(4)
    map_from_base[:3, 3] = [1, 2, 3]
    map_from_camera = map_from_base.copy()
    map_from_camera[0, 3] += 0.25
    snapshot = tmp_path / "capture.npz"
    np.savez(snapshot, rgb_bgr=rgb_bgr, depth_m=depth, K=K,
             map_from_base=map_from_base, map_from_camera=map_from_camera)

    mesh = trimesh.creation.box(extents=[0.131, 0.120, 0.040])
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=mesh.vertices[:, :2] + 0.5, image=Image.new("RGB", (4, 4), (128, 50, 15)),
    )
    pose = np.eye(4)
    pose[2, 3] = 0.6
    responses = {
        "/owl_detect": {
            "bboxes": [[0, 0, 1, 1], [.37, .38, .63, .62], [.4, .4, .6, .6], [.1, .1, .2, .2]],
            "scores": [0.99, 0.9, 0.8, 0.7],
            "box_names": ["bottle", "bottle", "bottle", "mug"],
        },
        "/sam_mask_by_bbox": {"result": [
            {"segmentation": encode_bytes(pickle.dumps(mask, protocol=4))},
            {"segmentation": encode_bytes(pickle.dumps(np.zeros_like(mask), protocol=5))},
        ]},
        "/sam3d_query": {"glb": encode_bytes(mesh.export(file_type="glb")), "scale": [1]},
        "/fp_registration_query": {"pose": pose.tolist()},
    }
    requests = {}

    class Service(BaseHTTPRequestHandler):
        def do_POST(self):
            requests[self.path] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            body = json.dumps(responses[self.path]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Service) as server:
        host = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        output = tmp_path / "results"
        monkeypatch.setattr(sys, "argv", [
            "onboard", "--data", str(snapshot), "--objects", "bottle", "mug", "--output", str(output),
            "--owl-url", host + "/owl_detect", "--sam-url", host + "/sam_mask_by_bbox",
            "--sam3d-url", host + "/sam3d_query", "--fp-url", host + "/fp_registration_query",
        ])
        try:
            assert onboard.main() == 0
        finally:
            server.shutdown()
            thread.join()

    assert requests["/owl_detect"]["text_queries"] == ["bottle", "mug"]
    assert requests["/sam_mask_by_bbox"]["bboxes"] == [[[36, 36, 60, 60]], [[10, 10, 19, 19]]]
    fp_payload = requests["/fp_registration_query"]
    assert fp_payload["intrinsics"] == K.tolist()
    assert base64.b64decode(fp_payload["mesh_file"]).startswith(b"glTF")
    assert np.frombuffer(base64.b64decode(fp_payload["depth"]), dtype="<f4").reshape(size, size)[48, 48] == 0
    assert base64.b64decode(fp_payload["mask"])[48 * size + 48] == 0
    report = json.loads((output / "results.json").read_text())
    assert [item["label"] for item in report["errors"]] == ["mug"]
    item, = report["objects"]
    assert item["label"] == "bottle" and item["accepted"]
    assert (output / item["mesh"]).is_file() and (output / item["texture"]).is_file()
    object_pose = json.loads((output / item["pose"]).read_text())
    assert object_pose["frame_id"] == "fr3_link0"
    np.testing.assert_allclose(object_pose["position_m"], [0.25, 0, 0.60], atol=0.006)
