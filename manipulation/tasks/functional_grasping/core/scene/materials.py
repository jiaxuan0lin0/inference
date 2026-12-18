from __future__ import annotations

from collections.abc import Callable

import isaaclab.sim as sim_utils
from isaaclab.utils.configclass import configclass

"""One scene-global PhysX material per dataset object instead of one per environment.

PhysX allows 64K materials per process, and every material prim inside an environment becomes its own PhysX material
when the environment is cloned. The hand carries three; with one more in every dataset object, 16384 environments per
GPU reach the limit (``PxPhysics::createMaterial: limit of 64K materials reached``) and the shapes whose material is
not created fall back to the default one. Like the table's ``OakTable`` material, an object's collision shapes are
therefore bound to a copy of its own material outside the environment namespace (same authored values, one copy per
object key) and the object's local material prim is deactivated. The object's restitution is the authored one; its
static and dynamic friction are ``OBJECT_FRICTION``.
"""


SHARED_OBJECT_MATERIAL_ROOT = "/World/PhysicsMaterials/Objects"
# User 12-18: every dataset object's static and dynamic friction (the dataset USDs author 0.6 at /Object/PhysicsMaterial);
# the friction randomization (core/scene/friction.py) scales this nominal value.
OBJECT_FRICTION = 0.5


def _authored(prim) -> dict:
    return {attr.GetName(): (str(attr.GetTypeName()), attr.Get()) for attr in prim.GetAttributes()
            if attr.HasAuthoredValue()}


def share_physics_materials(root, global_root: str) -> int:
    """Bind the collision prims under ``root`` to stage-global copies of their physics materials.

    Each physics material prim under ``root`` is copied once to ``global_root/<prim name>`` (applied schemas and every
    authored attribute; an existing copy must match) and deactivated after its collision prims are rebound. Returns
    the number of rebound collision prims.
    """

    from pxr import Sdf, Usd, UsdPhysics, UsdShade

    stage = root.GetStage()
    local = [prim for prim in Usd.PrimRange(root) if prim.HasAPI(UsdPhysics.MaterialAPI)]
    shared = {}
    for prim in local:
        path = Sdf.Path(global_root).AppendChild(prim.GetName())
        schemas, values = list(prim.GetAppliedSchemas()), _authored(prim)
        copy = stage.GetPrimAtPath(path)
        if copy.IsValid():
            if list(copy.GetAppliedSchemas()) != schemas or _authored(copy) != values:
                raise ValueError(f"Shared physics material {path} differs from {prim.GetPath()}.")
        else:
            copy = UsdShade.Material.Define(stage, path).GetPrim()
            for schema in schemas:
                copy.AddAppliedSchema(schema)
            for name, (type_name, value) in values.items():
                copy.CreateAttribute(name, Sdf.ValueTypeNames.Find(type_name)).Set(value)
        shared[prim.GetPath()] = UsdShade.Material(copy)
    rebound = 0
    for prim in Usd.PrimRange(root):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        if material and material.GetPath() in shared:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                shared[material.GetPath()], UsdShade.Tokens.weakerThanDescendants, "physics"
            )
            rebound += 1
    for prim in local:
        prim.SetActive(False)
    return rebound



_MATERIAL_IDENTIFIER_PREFIX = "_fgkey_"


def _material_identifier(key: str) -> str:
    """Injectively encode object keys only at the USD prim-name boundary."""
    from pxr import Sdf

    if not isinstance(key, str) or not key:
        raise ValueError("A shared-material key must be a nonempty string.")
    if Sdf.Path.IsValidIdentifier(key) and not key.startswith(_MATERIAL_IDENTIFIER_PREFIX):
        return key
    # Reserve the prefix: an already-valid key beginning with it is encoded too,
    # so it cannot alias the encoding of an invalid key.
    return _MATERIAL_IDENTIFIER_PREFIX + key.encode("utf-8").hex()


def spawn_usd_with_shared_physics_materials(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """``spawn_from_usd``, the object's physics materials set to ``OBJECT_FRICTION`` (static and dynamic), then
    :func:`share_physics_materials` under ``SHARED_OBJECT_MATERIAL_ROOT/<material_key>``.

    Heterogeneous cloning spawns each object once, at the first environment that uses it, and clones that source:
    rebinding the source shares the material with every clone.
    """

    if not cfg.material_key:
        raise ValueError("A shared-material USD needs a material_key.")
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    from pxr import Usd, UsdPhysics

    prim = spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    materials = [UsdPhysics.MaterialAPI(material) for material in Usd.PrimRange(prim)
                 if material.HasAPI(UsdPhysics.MaterialAPI)]
    if not materials:
        raise ValueError(f"{cfg.usd_path} has no physics material to set the object friction on.")
    for material in materials:
        material.CreateStaticFrictionAttr().Set(OBJECT_FRICTION)
        material.CreateDynamicFrictionAttr().Set(OBJECT_FRICTION)
    share_physics_materials(prim, f"{SHARED_OBJECT_MATERIAL_ROOT}/{_material_identifier(cfg.material_key)}")
    return prim


@configclass
class SharedMaterialUsdFileCfg(sim_utils.UsdFileCfg):
    """A USD file whose physics materials become one scene-global copy per ``material_key``."""

    func: Callable = spawn_usd_with_shared_physics_materials
    material_key: str = ""


__all__ = ['OBJECT_FRICTION', 'SHARED_OBJECT_MATERIAL_ROOT', 'SharedMaterialUsdFileCfg', 'share_physics_materials', 'spawn_usd_with_shared_physics_materials']

