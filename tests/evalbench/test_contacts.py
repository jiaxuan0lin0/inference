"""The evaluation's contact law against the training's Warp kernels, on random contacts."""

from types import SimpleNamespace

import numpy as np
import pytest

from evalbench.contacts import ContactLaw

wp = pytest.importorskip("warp")
pytest.importorskip("newton")

CONTACTS, GEOMS, BODIES, KEYS = 400, 24, 8, 7


def scene(rng) -> SimpleNamespace:
    from manipulation.physics.newton.pair_friction import PairFrictionCfg

    geom_class = rng.integers(-1, 6, GEOMS)
    geom_class[:10] = [0] * 5 + [1] * 5
    pad, cover = np.full(GEOMS, -1), np.full(GEOMS, -1)
    pad[:5], cover[5:10] = np.arange(5), np.arange(5)
    geom_class[10:] = np.where(geom_class[10:] == 0, 4, geom_class[10:])
    cfg = PairFrictionCfg()
    torsion = cfg.pad_torsion
    law = {"pair_mu": np.array(cfg.table()), "class_material": np.array(cfg.material_values()),
           "torsion_table": np.array(cfg.torsion_table()), "torsion_gain": np.array(torsion.gains()),
           "torsion_law": np.array([torsion.exponent, torsion.r_min, torsion.r_max]),
           "cover_frame": np.linalg.qr(rng.normal(size=(5, 3, 3)))[0], "cover_origin": rng.normal(size=(5, 3)) * 1e-3,
           "cover_lower": np.full((5, 2), -0.02), "cover_cell": np.full(5, 0.04 / 64),
           "cover_floor": rng.uniform(-0.02, 0.02, (5, 64, 64)), "pad_ke": np.full((1, 5), 5800.0),
           "pad_kd": np.full((1, 5), 44.72)}
    model = SimpleNamespace(geom_bodyid=rng.integers(1, BODIES, GEOMS), opt=SimpleNamespace(timestep=1 / 240),
                            body_invweight0=rng.uniform(0.1, 20, (BODIES, 2)))
    return SimpleNamespace(model=model, geom_class=geom_class, geom_cover=cover, geom_pad=pad, law=law)


def contacts(rng) -> SimpleNamespace:
    frame = np.linalg.qr(rng.normal(size=(CONTACTS, 3, 3)))[0].reshape(CONTACTS, 9)
    first = rng.integers(0, GEOMS, CONTACTS)
    contact = SimpleNamespace(geom=np.stack((first, (first + rng.integers(1, GEOMS, CONTACTS)) % GEOMS), 1),
                              dist=rng.uniform(-2e-3, 2e-3, CONTACTS), frame=frame,
                              pos=rng.uniform(-0.02, 0.02, (CONTACTS, 3)), friction=np.full((CONTACTS, 5), 0.5),
                              solref=np.full((CONTACTS, 2), [1 / 120, 1.0]),
                              solimp=np.tile([0.99, 0.999, 0.001, 0.5, 2.0], (CONTACTS, 1)))
    return SimpleNamespace(ncon=CONTACTS, contact=contact, xpos=rng.normal(size=(BODIES, 3)) * 5e-3,
                           xmat=np.linalg.qr(rng.normal(size=(BODIES, 3, 3)))[0].reshape(BODIES, 9))


def training_law(scene, data, factors, scale) -> tuple[np.ndarray, np.ndarray]:
    """(friction, solref) of the contacts from the training's three kernels."""
    from manipulation.physics.newton import pad_compliance, pair_friction

    law, c = scene.law, data.contact
    body = scene.model.geom_bodyid[c.geom]
    offset = 0.5 * c.dist[:, None] * c.frame[:, :3]
    local = [np.einsum("nji,nj->ni", data.xmat[body[:, s]].reshape(-1, 3, 3), p - data.xpos[body[:, s]])
             for s, p in enumerate((c.pos - offset, c.pos + offset))]
    ints = lambda v: wp.array(np.asarray(v, dtype=np.int32), dtype=wp.int32, device="cpu")  # noqa: E731
    floats = lambda v, t=wp.float32: wp.array(np.asarray(v, dtype=np.float32), dtype=t, device="cpu")  # noqa: E731
    head = [ints([CONTACTS]), ints(c.geom[:, 0]), ints(c.geom[:, 1])]
    ids, count, slots, keys = ints(range(CONTACTS)), ints([CONTACTS]), ints(scene.geom_pad), ints(scene.geom_class + 1)
    patches = wp.zeros((5 * KEYS, 2), dtype=wp.int64, device="cpu")
    distance, friction = floats(c.dist), floats(c.friction, pair_friction.vec5)
    solref = floats(c.solref, wp.vec2)
    wp.launch(pad_compliance.pad_patch_depth_kernel, dim=CONTACTS, device="cpu",
              inputs=[*head, ids, count, distance, slots, keys, KEYS, patches])
    wp.launch(pair_friction.pair_friction_kernel, dim=CONTACTS, device="cpu", inputs=[
        *head, *(floats(p, wp.vec3) for p in local), ids, count, ints(scene.geom_class), ints(scene.geom_cover),
        ints(np.zeros(GEOMS)), floats(law["cover_frame"], wp.mat33), floats(law["cover_origin"], wp.vec3),
        floats(law["cover_lower"], wp.vec2), floats(law["cover_cell"]), floats(law["cover_floor"]),
        floats(law["pair_mu"]), floats(law["class_material"]), floats(factors[None]), floats(law["torsion_table"]), True,
        slots, keys, KEYS, patches, floats(law["torsion_gain"]), *map(float, law["torsion_law"]), friction])
    wp.launch(pad_compliance.pad_patch_solref_kernel, dim=CONTACTS, device="cpu", inputs=[
        *head, ids, count, distance, wp.array(c.geom.astype(np.int32), dtype=wp.vec2i, device="cpu"),
        ints(np.zeros(CONTACTS)), ints(np.full(CONTACTS, 4)), friction, floats(c.solimp, pad_compliance.vec5),
        ints(scene.model.geom_bodyid), floats(scene.model.body_invweight0[None], wp.vec2), floats([10 ** -0.5]), True,
        floats([1 / 240]), True, slots, keys, KEYS, patches, floats(law["pad_ke"] * scale), floats(law["pad_kd"]),
        solref])
    return friction.numpy(), solref.numpy()


def test_the_law_is_the_trainings():
    rng = np.random.default_rng(0)
    world, data = scene(rng), contacts(rng)
    factors, scale = rng.uniform(0.5, 2.0, 6), 1.7
    friction, solref = training_law(world, data, factors, scale)
    ContactLaw(world, factors, scale).apply(data)
    np.testing.assert_allclose(data.contact.friction, friction, rtol=2e-5)
    np.testing.assert_allclose(data.contact.solref, solref, rtol=2e-4)
    changed = (friction[:, 0] != 0.5).mean(), (solref[:, 0] != solref[0, 0]).mean()
    assert min(changed) > 0.2
