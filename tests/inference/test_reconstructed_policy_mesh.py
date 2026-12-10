import numpy as np
import pytest
import trimesh

from inference.runtime.objects import load_mesh
from scripts.functional_grasping.build_point_token_table import check_mesh


@pytest.mark.parametrize("missing_face", [False, True])
def test_back_to_back_flap_on_reconstruction(tmp_path, missing_face):
    solid = trimesh.creation.box(extents=[0.2, 0.06, 0.1])
    a, b = solid.edges_unique[0]
    tip = len(solid.vertices)
    vertices = np.vstack([solid.vertices, [0.12, 0.03, 0.05]])
    faces = solid.faces[1:] if missing_face else solid.faces
    mesh = trimesh.Trimesh(vertices, np.vstack([faces, [a, b, tip], [tip, b, a]]), process=False)
    path = tmp_path / "object.glb"
    mesh.export(path)
    if missing_face:
        with pytest.raises(ValueError, match="not closed"):
            check_mesh(*load_mesh(path), "object")
    else:
        vertices, faces = load_mesh(path)
        check_mesh(vertices, faces, "object")
        recovered = trimesh.Trimesh(vertices, faces, process=False)
        assert len(faces) == len(solid.faces)
        np.testing.assert_allclose(recovered.bounds, solid.bounds)
        assert recovered.volume == pytest.approx(solid.volume)


def test_closed_shells_touching_along_an_edge_keep_their_geometry(tmp_path):
    lower = trimesh.creation.box()
    upper = lower.copy()
    upper.apply_translation([1., 1., 0.])
    original = trimesh.util.concatenate([lower, upper])
    path = tmp_path / "pinched.glb"
    original.export(path)
    vertices, faces = load_mesh(path)
    check_mesh(vertices, faces, "pinched")
    # The policy samples the same oriented triangles at the same metric coordinates.
    expected = sorted(map(tuple, original.triangles.reshape(-1, 9)))
    assert sorted(map(tuple, vertices[faces].reshape(-1, 9))) == expected
