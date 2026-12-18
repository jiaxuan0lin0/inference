from __future__ import annotations
import dataclasses
import json
import os
from typing import ClassVar

import numpy as np
from .targets.defaults import DEFAULT_TARGET_SET

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg, ViewerCfg
from isaaclab.utils.configclass import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.physics import PhysxCfg

from manipulation.tasks.functional_grasping.core.constants import (
    DATASET_TARGET_POSITION_INPUT_SCALE_M,
    DECIMATION,
    PHYSICS_FREQUENCY_HZ,
)
from manipulation.tasks.functional_grasping.core.control.actions import ActionsCfg
from manipulation.tasks.functional_grasping.core.control.command_filter import COMMAND_EMA_WEIGHT
from manipulation.tasks.functional_grasping.core.scene.object_catalog import (
    dataset_object_cfgs,
    dataset_object_spawn_cfg,
)
from manipulation.tasks.functional_grasping.core.scene.scene_cfg import (
    HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES,
    ArmTabletopSceneCfg,
    TabletopSceneCfg,
    object_table_contact_sensor,
)
from manipulation.tasks.functional_grasping.core.targets.build_geometry import DEX_CUBE_EDGE_M
from manipulation.tasks.functional_grasping.core.targets.target_set import load as load_target_set
from manipulation.tasks.functional_grasping.core.targets.derived_inputs import read_assembled
from manipulation.tasks.functional_grasping.core.task_state.tracker import (
    GraspTargetCfg,
)
from manipulation.tasks.functional_grasping.core.video_recorder import (
    EnvRelativeVideoRecorderCfg,
)
from manipulation.tasks.functional_grasping.shape.keypoints import USD_KEYPOINTS_PATH
from manipulation.tasks.functional_grasping.shape.point_tokens import POINT_TOKEN_TABLE_PATH
from manipulation.tasks.functional_grasping.shape.policy_table import POLICY_SHAPE_TABLE_PATH

DATASET_OBJECT_INITIAL_POSITION_M = (0.0, 0.0, 0.5)


@configclass
class SimulationCfg(sim_utils.SimulationCfg):
    """Simulation and optional visualization settings for the floating task."""

    # Expose the default backend settings for per-run GPU buffer overrides.
    physics: PhysxCfg = PhysxCfg(enable_external_forces_every_iteration=True)

    render: sim_utils.RenderCfg = sim_utils.RenderCfg(
        rendering_mode="balanced",
        carb_settings={"/rtx/raytracing/cached/enabled": True},
    )
    default_visualizer_cfg: VisualizerCfg = VisualizerCfg(
        eye=(2.0, -2.0, 1.5),
        lookat=(0.35, 0.0, 0.35),
        max_visible_envs=1,
        visible_env_indices=[0],
        randomly_sample_visible_envs=False,
    )


def _tabletop_scene() -> TabletopSceneCfg:
    """The scene of every stage: the object/table sensor (Contact's acquisition, the place search's and Grasp's
    table-press charge), and room for 64 contact points per prim on every hand-body sensor but the palm's object sensor
    (all stages establish, retain and certify on the same inner/side region)."""

    scene = TabletopSceneCfg(num_envs=4096, env_spacing=2.0, replicate_physics=True,
                             table_object_contact=object_table_contact_sensor())
    for sensor_name in HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES:
        if sensor_name != "palm_object_contact":
            getattr(scene, sensor_name).max_contact_data_count_per_prim = 64
    return scene


def arm_tabletop_scene() -> ArmTabletopSceneCfg:
    """``_tabletop_scene`` for the FR3-mounted hand at the box table."""

    scene = ArmTabletopSceneCfg(num_envs=4096, env_spacing=2.0, replicate_physics=True,
                                table_object_contact=object_table_contact_sensor())
    for sensor_name in HAND_OBJECT_TABLE_CONTACT_SENSOR_NAMES:
        if sensor_name != "palm_object_contact":
            getattr(scene, sensor_name).max_contact_data_count_per_prim = 64
    return scene


@configclass
class TabletopHandEnvCfg(ManagerBasedRLEnvCfg):
    """What every stage shares: the floating base and Sharpa hand on the tabletop scene, 240 Hz physics under the 20 Hz
    policy, the base, hand and task-state actions, finite episodes. A stage declares its observations, events, rewards,
    terminations, curriculum and episode length."""

    viewer: ViewerCfg = ViewerCfg(
        eye=(2.0, -2.0, 1.5),
        lookat=(0.35, 0.0, 0.35),
        origin_type="env",
        env_index=0,
    )
    video_recorder: EnvRelativeVideoRecorderCfg = EnvRelativeVideoRecorderCfg(
        origin_type="env",
        env_index=-1,
    )
    scene: TabletopSceneCfg = _tabletop_scene()
    actions: ActionsCfg = ActionsCfg()
    # The command filter's weight w (core/control/command_filter.py): the hand's joint-target and feed-forward requests
    # and the FR3 arm's joint-speed requests execute w x this step's request + (1 - w) x the previous executed one. The
    # one value the action terms and the hand / wrist mean high-pass read; w = 1 executes every request unchanged.
    command_ema_weight: float = COMMAND_EMA_WEIGHT

    decimation: int = DECIMATION
    is_finite_horizon: bool = True
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / PHYSICS_FREQUENCY_HZ,
        render_interval=DECIMATION,
    )
    wait_for_textures = False
    target_set: str = DEFAULT_TARGET_SET
    targets: tuple[int, ...] | None = None
    # Whether each rank runs only the targets of the objects it owns (AdjustOnTable, B2 11-26): the reset's
    # selected_target_ids are then the rank's own targets in ascending id order (one owner rank per physical object,
    # required at the final target binding, ensure_configured_targets); otherwise every rank holds the whole selection
    # in its requested order (Grasp, Contact, PoseSearch). A property of the stage, not a run option.
    RANK_LOCAL_TARGETS: ClassVar[bool] = False
    # The whole selection in its requested order, the same on every rank (configure_targets): the contracts, the logs'
    # target list and the checkpoints name it.
    global_target_ids: tuple[int, ...] = ()
    target_artifacts: dict[str, str] = {}
    requires_dataset_objects: bool = False
    shard_objects_across_ranks: bool = True
    object_shards: tuple[tuple[int, ...], ...] = ()
    object_spawn_slots: tuple[int, ...] = ()
    # Per catalog slot its physical object (core/scene/clone_strategy.object_identity): the object-level partition's and
    # the object-balanced clone strategy's slot -> object map.
    object_keys: tuple[str, ...] = ()
    # Explicit environments per spawn slot (cfg.object_spawn_slots order, summing to scene.num_envs) in place of the
    # object-balanced quotas (clone_strategy.assign); empty: those quotas. Offline tools only (the near-hold check's
    # lanes follow its holds per object); training never sets it.
    object_lane_quotas: tuple[int, ...] = ()
    # The runner's hand-command smoothness lanes (agent.hand_command_smoothness.lanes): the scene's clone reserves the
    # training lanes before them (clone_strategy.scene_training_lanes, every object on at least one). train.py binds it
    # from the agent configuration before the scene is built (clone_strategy.bind_smoothness_lanes); the runner checks
    # the reserved range on every rank.
    smoothness_lanes: int = 256
    # The frozen object-shape table (core/mdp/object_shape.py, the ``object_shape`` group of actor and critic).
    shape_table_path: str = str(POLICY_SHAPE_TABLE_PATH)
    # The actor's hand-object geometry (core/mdp/hand_object_geometry.py, a stage's ``hand_object_geometry`` group): the
    # keypoint file; the token snapshot of shape/point_tokens.py, read by the actor's attention readout.
    hand_keypoints_path: str = str(USD_KEYPOINTS_PATH)
    # The point-token table (shape/point_tokens.py; built by scripts/functional_grasping/build_point_token_table.py).
    point_token_table_path: str = str(POINT_TOKEN_TABLE_PATH)


# The frozen scene's rows: their rest height against the upright object's (its hull's lowest point) [m].
FROZEN_REST_HEIGHT_TOLERANCE_M = 1.0e-6
# The object the frozen single-object scene spawns (scene_cfg.TabletopSceneCfg.object: the repository DexCube USD at
# scale 1, the 6 cm cube of targets/build.py's dex_cube entry) and that USD's hull, its eight corners [m].
FROZEN_SCENE_OBJECT_KEY, FROZEN_SCENE_SCALE = "dex_cube", 1.0
FROZEN_SCENE_HULL_M = DEX_CUBE_EDGE_M * np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5)
                                                  for z in (-0.5, 0.5)])


def require_frozen_rest(rest_quaternion_xyzw, rest_height_m, hull_points_m) -> None:
    """A frozen single-object scene spawns its object upright at its recorded position: every selected row must rest
    upright - the identity rotation, either quaternion sign - at the upright object's physical rest height (its hull's
    lowest point below the origin; Codex r11: a 150 mm row was accepted and spawned at 31 mm, (0, 0, 0, -1) refused)."""
    rest = np.asarray(rest_quaternion_xyzw, dtype=np.float64).reshape(-1, 4)
    heights = np.asarray(rest_height_m, dtype=np.float64).reshape(-1)
    physical = float(-np.asarray(hull_points_m, dtype=np.float64)[:, 2].min())
    upright = (np.abs(np.abs(rest[:, 3]) - 1.0) <= 1.0e-9) & (np.abs(rest[:, :3]) <= 1.0e-9).all(1)
    if not upright.all() or (np.abs(heights - physical) > FROZEN_REST_HEIGHT_TOLERANCE_M).any():
        raise ValueError(f"A frozen single-object scene needs every selected target upright at the object's rest height "
                         f"{physical:.4f} m; got orientations {rest[~upright][:4].tolist()} and heights "
                         f"{sorted(set(heights.round(6).tolist()))[:8]}")


def require_frozen_scene(target_set, selected_targets) -> None:
    """A frozen single-object scene spawns the repository DexCube (FROZEN_SCENE_*), whatever the set declares: the
    selection's one object must be that cube at its scale, and every selected row must rest upright at that cube's rest
    height - checked against the spawned USD's hull, not the declared geometry (Codex r13: a set declaring a mug's USD
    and hull passed at 71.812 mm and then spawned the DexCube at 31 mm; a DexCube set without its optional geometry
    field failed)."""
    slots = set(selected_targets.object_slots)
    if len(slots) != 1:
        raise ValueError("A frozen single-object scene requires exactly one object")
    declared = target_set.metadata["objects"][next(iter(slots))]
    if declared["object_key"] != FROZEN_SCENE_OBJECT_KEY or float(declared["scale"]) != FROZEN_SCENE_SCALE:
        raise ValueError(f"A frozen single-object scene spawns {FROZEN_SCENE_OBJECT_KEY!r} at scale "
                         f"{FROZEN_SCENE_SCALE}; the set declares {declared['object_key']!r} at scale "
                         f"{declared['scale']}")
    rows = list(selected_targets.slots)
    require_frozen_rest(target_set.arrays["rest_quaternion_xyzw"][rows], target_set.arrays["rest_height_m"][rows],
                        FROZEN_SCENE_HULL_M)


def configure_targets(cfg: TabletopHandEnvCfg) -> None:
    """Bind explicit native TargetSet fields before scene construction: the selection, the object partition over the
    ranks and the rank's targets (``RANK_LOCAL_TARGETS``: its own objects' targets; otherwise the whole selection)."""
    target_set = load_target_set(cfg.target_set)
    selected_targets = target_set.select(target_set.target_ids if cfg.targets is None else cfg.targets)
    cfg.global_target_ids = selected_targets.target_ids
    profiles = [target_set.metadata["objects"][slot]["scene_profile"] for slot in selected_targets.object_slots]
    if all(profile.get("binding") == "frozen_single_object_scene" for profile in profiles):
        # Its reset places the spawned DexCube upright at the recorded position (no catalog): every row must rest so.
        require_frozen_scene(target_set, selected_targets)
        # Preserve the explicitly recorded original scene and its observation scale.
        original = _tabletop_scene().object
        cfg.scene.object = original.replace(spawn=original.spawn.replace(rigid_props=cfg.scene.object.spawn.rigid_props),
                                           init_state=original.init_state.replace(pos=tuple(profiles[0]["initial_position_m"])))
        cfg.actions.task_state.object_catalog = ()
        # No catalog volume: the frozen scene keeps its USD mass (core/scene/object_density.py).
        if getattr(cfg.events, "object_density", None) is not None:
            cfg.events.object_density = None
        cfg.object_shards = ()
        cfg.object_spawn_slots = ()
        cfg.object_keys = ()
        cfg.actions.task_state.target_position_input_scale_m = 0.1
    else:
        configure_dataset_objects(cfg, dataset_object_cfgs(selected_targets.objects), selected_targets)
    if cfg.requires_dataset_objects and not cfg.actions.task_state.object_catalog:
        raise ValueError("This stage needs dataset objects with registered geometry.")
    run_targets = target_set.select(_run_target_ids(cfg, selected_targets))
    cfg.actions.task_state.grasp_targets = tuple(
        GraspTargetCfg(
            object_key=target.object_key,
            palm_position_object_m=target.palm_position_object_m,
            palm_quaternion_object_xyzw=target.palm_quaternion_object_xyzw,
            hand_q_rad=target.hand_q_rad,
        )
        for target in run_targets
    )
    params = cfg.events.reset_scene.params
    params["target_set_path"] = str(target_set.path)
    params["selected_target_ids"] = run_targets.target_ids
    previous = getattr(cfg, "__target_artifact_defaults__", {})
    defaults = {}
    for parameter,kind in cfg.target_artifacts.items():
        current = params.get(parameter)
        if current is None or current == previous.get(parameter):
            default = str(target_set.derived_path(kind))
            params[parameter] = default
            defaults[parameter] = default
        else:
            read_assembled(current, kind, target_set=target_set.digest)
    cfg.__target_artifact_defaults__ = defaults
    bind_target_tables(cfg, target_set)
    if "arm_start_table_path" in cfg.target_artifacts:
        # The FR3-mounted hand: every target trains; the arm start table (core/mdp/arm_starts.py, v6) names those with
        # near cells (near and hover starts) and those with hover cells only.
        from .mdp.arm_starts import start_classes
        near_capable, hover_only = start_classes(params["arm_start_table_path"], run_targets.target_ids)
        print(f"[INFO] FR3 arm start table: {len(near_capable)} of {len(run_targets.target_ids)} targets have near "
              f"cells (near and hover starts).", flush=True)
        if hover_only:
            print(f"[INFO] FR3 arm start table: no near cell, the hover start only ({len(hover_only)} targets): "
                  f"{list(hover_only)}", flush=True)
    cfg.__target_binding__ = _target_binding(cfg)


# A target set's own environment tables, in its directory and committed with it: a JSON mapping of dotted environment-
# configuration paths (as Hydra's env.<path>) to the files of the tables keyed by its targets or objects - the way
# tables, the rope value, the object SDF, the shape and point-token tables. A set without the file runs
# on the configuration's defaults.
TARGET_TABLES_FILE = "env_tables.json"


def bind_target_tables(cfg, target_set) -> None:
    """Bind the target set's environment tables (TARGET_TABLES_FILE) to the fields still at their default or at the
    previous binding's value; an explicitly set field (a Hydra override) stays. The previous binding's fields this set
    does not name return to their defaults."""
    path = target_set.path / TARGET_TABLES_FILE
    tables = json.loads(path.read_text()) if path.is_file() else {}
    if not isinstance(tables, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in tables.items()):
        raise ValueError(f"{path}: needs a mapping of environment-configuration paths to table files.")
    previous = getattr(cfg, "__target_table_values__", {})
    bound = {}
    for name in dict.fromkeys((*previous, *tables)):
        *parents, field = name.split(".")
        owner = cfg
        for part in parents:
            owner = getattr(owner, part, None)
        spec = next((f for f in dataclasses.fields(owner) if f.name == field), None) \
            if dataclasses.is_dataclass(owner) else None
        if spec is None:
            raise ValueError(f"{path}: {name} is not a field of {type(cfg).__name__}.")
        default = spec.default if spec.default is not dataclasses.MISSING else spec.default_factory()
        current = getattr(owner, field)
        if current != default and current != previous.get(name):
            continue
        setattr(owner, field, tables.get(name, default))
        if name in tables:
            bound[name] = tables[name]
    cfg.__target_table_values__ = bound


def _run_target_ids(cfg: TabletopHandEnvCfg, selected_targets) -> tuple[int, ...]:
    """The targets this rank runs: the whole selection in its requested order, or (``RANK_LOCAL_TARGETS`` with a disjoint
    object partition over several ranks) the targets of the objects of the rank's shard in ascending id order. One rank
    (or shards that are not disjoint: refused for a multi-rank run at the final binding, require_rank_local_shards)
    keeps the whole selection in its requested order, as before the rank-local targets (fr3-ladder B3)."""
    ids = selected_targets.target_ids
    if not cfg.RANK_LOCAL_TARGETS or not disjoint_object_shards(cfg):
        return ids
    catalog_slot = {slot: k for k, slot in enumerate(selected_targets.object_slots)}
    own = set(cfg.object_spawn_slots)
    objects = selected_targets.target_set.arrays["object_slot"]
    return tuple(sorted(target for target, slot in zip(ids, selected_targets.slots)
                        if catalog_slot[int(objects[slot])] in own))


def disjoint_object_shards(cfg: TabletopHandEnvCfg) -> bool:
    """Whether the object partition gives the catalog's slots - each exactly once - to several ranks, every rank some,
    and every slot of one physical object (cfg.object_keys) to the same rank (core/targets/object_sharding
    .partition_objects builds such a partition)."""
    shards = tuple(tuple(shard) for shard in getattr(cfg, "object_shards", ()))
    slots = [slot for shard in shards for slot in shard]
    keys = tuple(cfg.object_keys)
    if len(shards) < 2 or not all(shards) or sorted(slots) != list(range(len(keys))):
        return False
    owner = {}
    return all(owner.setdefault(keys[slot], rank) == rank for rank, shard in enumerate(shards) for slot in shard)


def require_rank_local_shards(cfg: TabletopHandEnvCfg) -> None:
    """A multi-rank run of a stage with rank-local targets needs one owner rank per physical object (decided from the
    actual world size, after the final target binding). Refused otherwise: fewer physical objects than ranks, or
    object sharding switched off."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not cfg.RANK_LOCAL_TARGETS or world_size <= 1:
        return
    if not cfg.shard_objects_across_ranks:
        raise ValueError(f"{type(cfg).__name__} on {world_size} ranks runs each rank's own objects' targets: "
                         f"shard_objects_across_ranks must be on.")
    if not disjoint_object_shards(cfg) or len(cfg.object_shards) != world_size:
        objects = len(dict.fromkeys(cfg.object_keys))
        raise ValueError(f"{type(cfg).__name__} on {world_size} ranks needs one owner rank per physical object, so at "
                         f"least {world_size} physical objects; the selection has {objects}.")


def _target_binding(cfg):
    return (str(cfg.target_set), None if cfg.targets is None else tuple(cfg.targets),
            cfg.shard_objects_across_ranks, int(os.environ.get("WORLD_SIZE", "1")),
            int(os.environ.get("RANK", "0")))


def ensure_configured_targets(cfg: TabletopHandEnvCfg) -> None:
    """Hydra applies explicit fields after config construction; bind changed selections before building the scene, then
    check the final binding's rank-local shards (require_rank_local_shards)."""
    binding = _target_binding(cfg)
    if getattr(cfg, "__target_binding__", None) != binding:
        configure_targets(cfg)
    require_rank_local_shards(cfg)


def configure_dataset_objects(cfg: TabletopHandEnvCfg, specs, targets) -> None:
    """Spawn the selected dataset objects, one per environment, in the order of the tracker's catalog."""

    reach = max(abs(value) for target in targets for value in target.palm_position_object_m)
    if reach > DATASET_TARGET_POSITION_INPUT_SCALE_M:
        raise ValueError(f"A selected palm target lies {reach:.3f} m from its object origin along an axis; the final-"
                         f"target input clips at {DATASET_TARGET_POSITION_INPUT_SCALE_M} m.")
    cfg.actions.task_state.object_catalog = tuple(specs)
    cfg.actions.task_state.target_position_input_scale_m = DATASET_TARGET_POSITION_INPUT_SCALE_M
    world_size = int(os.environ.get("WORLD_SIZE", "1")) if cfg.shard_objects_across_ranks else 1
    rank = int(os.environ.get("RANK", "0")) if cfg.shard_objects_across_ranks else 0
    if not 0 <= rank < world_size:
        raise ValueError("Invalid object-sharding rank")
    from .scene.clone_strategy import object_identity
    from .targets.object_sharding import partition_objects
    counts = targets.object_target_counts
    cfg.object_keys = tuple(object_identity(target_object) for target_object in targets.objects)
    cfg.object_shards = partition_objects(counts, cfg.object_keys, world_size)
    cfg.object_spawn_slots = cfg.object_shards[rank]
    cfg.scene.object = cfg.scene.object.replace(
        spawn=dataset_object_spawn_cfg(tuple(specs[k] for k in cfg.object_spawn_slots), cfg.scene.object.spawn.rigid_props),
        init_state=cfg.scene.object.init_state.replace(pos=DATASET_OBJECT_INITIAL_POSITION_M, rot=(0.0, 0.0, 0.0, 1.0)),
    )


__all__ = ['arm_tabletop_scene', 'DECIMATION', 'PHYSICS_FREQUENCY_HZ', 'SimulationCfg', 'TabletopHandEnvCfg', 'configure_targets',
           'disjoint_object_shards', 'ensure_configured_targets', 'require_frozen_rest', 'require_rank_local_shards']

