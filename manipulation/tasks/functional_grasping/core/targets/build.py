"""Stream the merged grasp dataset into deterministic, native TargetSets."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from .authored_mass import (AUTHORED_MASS_ROOT, DEFAULT_AUTHORED_MASS_DATASET, authored_object_fields,
                            cube_mass_fields, read_authored_pairs)
from .build_geometry import DEX_CUBE_EDGE_M, derive_geometry
from .derived_inputs import DerivedCache
from .target_set import SCHEMA, TargetSet, sha256_file

DEFAULT_DATASET = Path('/home/scc/pb24261876/ws/datasets/sharpa_functional_grasp')
TARGET_FIELD = 'hand_qpos_grasp_rad'
REPOSITORY_ROOT = Path(__file__).resolve().parents[5]


@dataclass(frozen=True)
class BuildOptions:
    objects: int = 50
    grasps_per_object: int = 1
    seed: int = 42
    scales: tuple[float, ...] = (0.11,)
    # Objects above this watertight visual volume at their scale [m^3] are not eligible (a geometric limit: the mass is
    # density x volume and the density is drawn per run, core/scene/object_density.py).
    max_volume_m3: float | None = None
    max_palm_shift_mm: float | None = None
    position_weight: float = 1.0
    orientation_weight: float = 1.0
    joint_weight: float = 1.0

    def validate(self):
        for name in ('objects', 'grasps_per_object', 'seed'):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == 'seed' else 1):
                raise ValueError(f'{name} must be an integer in its allowed range')
        if not self.scales or len(set(self.scales)) != len(self.scales):
            raise ValueError('scales must be a nonempty unique sequence')
        for scale in self.scales:
            if isinstance(scale, bool) or not math.isfinite(scale) or scale <= 0:
                raise ValueError('scales must be positive and finite')
        tokens = [float(np.float32(scale)) for scale in self.scales]
        if any(not math.isfinite(token) or token <= 0 for token in tokens) or len(set(tokens)) != len(tokens):
            raise ValueError('scales must have unique positive finite float32 dataset identities')
        for name in ('max_volume_m3', 'max_palm_shift_mm'):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not math.isfinite(value) or value <= 0):
                raise ValueError(f'{name} must be positive and finite when supplied')
        weights = (self.position_weight, self.orientation_weight, self.joint_weight)
        if any(isinstance(w, bool) or not math.isfinite(w) or w < 0 for w in weights) or not any(weights):
            raise ValueError('FPS weights must be nonnegative finite values with a positive component')


def seeded_rank(seed, identity):
    encoded = json.dumps([seed, identity], separators=(',', ':'), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).digest()


def nested_objects(candidates, count, seed):
    if type(count) is not int or count < 1 or count > len(candidates):
        raise ValueError(f'Need {count} eligible objects; only {len(candidates)} available')
    return sorted(candidates, key=lambda key: (seeded_rank(seed, key), key))[:count]


def farthest_grasps(position, quaternion, joints, labels, count, *, object_scale, options):
    """Deterministic FPS in position/rotation/joint space; ties follow source labels.

    Position is measured in dataset unit-object coordinates (metres / object scale),
    orientation by SO(3) geodesic radians, and hand difference by RMS joint radians.
    Weights and all tie/first-point rules are persisted in the TargetSet filters.
    """
    options.validate()
    labels = np.asarray(labels)
    n = len(labels)
    if labels.shape != (n,) or labels.dtype.kind not in 'iu' or len(np.unique(labels)) != n or np.any(labels <= 0):
        raise ValueError('FPS labels must be positive unique integers')
    if type(count) is not int or not 1 <= count <= n or not math.isfinite(object_scale) or object_scale <= 0:
        raise ValueError('FPS count/scale is invalid')
    arrays = [np.asarray(v, dtype=np.float64) for v in (position, quaternion, joints)]
    for value, width in zip(arrays, (3, 4, 22), strict=True):
        if value.shape != (n, width) or not np.isfinite(value).all():
            raise ValueError('FPS requires finite pose and22-joint arrays')
    pos, quat, q = arrays
    norms = np.linalg.norm(quat, axis=1)
    if np.any(np.abs(norms - 1) > 1e-4):
        raise ValueError('FPS quaternion must have unit length')
    # Normalization is local to distance computation; source arrays are never changed.
    quat = quat / norms[:, None]
    order = np.argsort(labels, kind='stable')
    first = min(order, key=lambda i: (seeded_rank(options.seed, int(labels[i])), int(labels[i])))
    nearest = np.full(n, np.inf, dtype=np.float64)
    chosen, available = [], np.ones(n, dtype=bool)
    index = int(first)
    for _ in range(count):
        chosen.append(index);available[index] = False
        dp = np.sum(((pos - pos[index]) / object_scale) ** 2, axis=1)
        dot = np.clip(np.abs(np.sum(quat * quat[index], axis=1)), 0, 1)
        dr = (2 * np.arccos(dot)) ** 2
        dq = np.mean((q - q[index]) ** 2, axis=1)
        distance = options.position_weight * dp + options.orientation_weight * dr + options.joint_weight * dq
        nearest = np.minimum(nearest, distance)
        candidates = order[available[order]]
        if len(candidates):
            index = int(candidates[np.argmax(nearest[candidates])])
    return np.asarray(chosen, dtype=np.int64)


def _tables(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.array(archive[key], copy=True) for key in archive.files}


def _eligible(v2, options, rest_table):
    """The selectable (object, scale) pairs: v2's printable, liftable pairs (``train_scale``, not excluded) with a
    usable rest mode in the authored-mass dataset's rest table ``rest_table`` (the lenient rest rule,
    scripts/functional_grasping/targets/finalize_rest_poses.py); the rest pose is the table's pinned
    ``default_rest_index`` (pinned to v2's first usable pose wherever the lenient rule admits it), the usable list its
    usable modes; ``v2_usable_rest_indices`` keeps the old rule's list for pinning other selections."""
    objects = _tables(v2 / 'objects.npz')
    rest = _tables(rest_table)
    names = objects['object_name'].tolist();rest_names = rest['object_name'].tolist()
    if len(set(names)) != len(names) or len(set(rest_names)) != len(rest_names):
        raise ValueError('v2 object/rest names must be unique')
    rest_of = {name:i for i,name in enumerate(rest_names)}
    result = {}
    selected_scales = {float(np.float32(scale)) for scale in options.scales}
    for i,name in enumerate(names):
        if name not in rest_of or bool(objects['excluded'][i]):
            continue
        j = rest_of[name]
        for k,scale in enumerate(objects['scales'].tolist()):
            if float(np.float32(scale)) not in selected_scales or not bool(objects['train_scale'][i,k]):
                continue
            rest_scales = np.flatnonzero(np.asarray(rest['scales'], dtype=np.float32) == np.float32(scale))
            if len(rest_scales) != 1:
                raise ValueError('v2 object/rest scale identities disagree')
            rk = int(rest_scales[0]);usable = np.flatnonzero(rest['usable'][j,rk])
            if not len(usable):
                continue
            # The watertight visual volume at this scale (open cavities excluded, sealed interiors solid).
            volume = float(objects['visual_volume_m3'][i]) * float(scale) ** 3
            if not math.isfinite(volume) or volume <= 0:
                raise ValueError(f'Invalid v2 volume for {name}/{scale}')
            if options.max_volume_m3 is not None and volume > options.max_volume_m3:
                continue
            ri = int(rest['default_rest_index'][j,rk])
            result[name,float(np.float32(scale))] = dict(
                name=name,scale=float(scale),volume_m3=volume,
                rest_quaternion_xyzw=rest['start_quat_xyzw'][j,rk,ri].astype(np.float64).tolist(),
                rest_height_m=float(rest['start_height_m'][j,rk,ri]),
                top_height_m=float(rest['top_height_m'][j,rk,ri]),
                spawn_clearance_m=float(rest['spawn_clearance_m']),
                usable_rest_indices=usable.tolist(),
                usable_rest_quaternions_xyzw=rest['start_quat_xyzw'][j,rk,usable].astype(np.float64).tolist(),
                usable_rest_heights_m=rest['start_height_m'][j,rk,usable].astype(np.float64).tolist(),
                default_rest_index=ri,v2_usable_rest_indices=np.flatnonzero(rest['v2_usable'][j,rk]).tolist())
    return result


def _cube_entry(archive, local, options):
    """The merged cube's own object metadata; no v2 row or rest-pose join."""
    # The merged dataset records the unit cube's volume at scale 1; the repository asset is the 6 cm cube.
    volume = float(archive['object_volume_m3'][local]) * DEX_CUBE_EDGE_M ** 3
    if not math.isfinite(volume) or volume <= 0:
        raise ValueError('DexCube source volume must be positive and finite')
    quaternion = np.asarray(archive['rest_quat_xyzw'][local], dtype=np.float64)
    height = np.asarray(archive['rest_height'][local], dtype=np.float64)
    if quaternion.ndim != 2 or quaternion.shape[1] != 4 or height.shape != quaternion.shape[:1]:
        raise ValueError('DexCube rest metadata has an invalid layout')
    valid = np.isfinite(quaternion).all(axis=1) & np.isfinite(height)
    indices = np.flatnonzero(valid)
    q = quaternion[indices]
    if len(indices) != 6 or not np.allclose(np.linalg.norm(q, axis=1), 1, rtol=0, atol=1e-6):
        raise ValueError('DexCube requires six finite unit rest orientations')
    if not np.allclose(height[indices], .5, rtol=0, atol=1e-7):
        raise ValueError('DexCube rest heights must describe the unit cube')
    # Every face must occur once. Preserve the recorded xyzw values and order.
    x, y, z, w = q.T
    up = np.stack((2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), axis=1)
    axes = np.round(up).astype(np.int64)
    if not np.allclose(up, axes, rtol=0, atol=1e-6) or set(map(tuple, axes)) != {
        (1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)
    }:
        raise ValueError('DexCube rest orientations must cover its six distinct faces')
    if options.max_volume_m3 is not None and volume > options.max_volume_m3:
        return None
    heights = height[indices] * DEX_CUBE_EDGE_M
    return dict(name='dex_cube',scale=1.0,dataset_scale=DEX_CUBE_EDGE_M,volume_m3=volume,
                rest_quaternion_xyzw=q[0].tolist(),rest_height_m=float(heights[0]),
                top_height_m=DEX_CUBE_EDGE_M,spawn_clearance_m=0.0,
                usable_rest_indices=indices.tolist(),usable_rest_quaternions_xyzw=q.tolist(),
                usable_rest_heights_m=heights.tolist())


def _shard_identity(path):
    match = re.fullmatch(r'shard_(\d+)\.npz', path.name)
    if not match or int(match[1]) >= 2**31 - 1:
        raise ValueError('Dataset shards need stable nonnegative int31 file indices')
    return int(match[1])


def _membership(archive, options):
    names = archive['object_name'];index = archive['object_index'];scale = archive['obj_scale']
    done = archive['done']
    if names.ndim != 1 or len(set(names.tolist())) != len(names) or index.dtype.kind not in 'iu' or index.ndim != 1:
        raise ValueError('Invalid shard object names/indices')
    if len(index) >= 2**32 or scale.shape != index.shape or done.shape != index.shape or done.dtype != np.bool_:
        raise ValueError('Shard row layout is invalid')
    if np.any(index < 0) or np.any(index >= len(names)) or not np.isfinite(scale).all():
        raise ValueError('Shard has invalid object/scale references')
    mask = np.array(done, copy=True)
    if options.max_palm_shift_mm is not None:
        shift = archive['palm_shift_mm']
        if shift.shape != index.shape or not np.isfinite(shift).all():
            raise ValueError('Palm-shift filter input is invalid')
        mask &= shift <= options.max_palm_shift_mm
    return names,index,scale,mask


def build_dataset(dataset=DEFAULT_DATASET, *, v2, cache: DerivedCache, options=BuildOptions(),
                  repository_root=REPOSITORY_ROOT, authored_mass=None):
    """Build selected v2-qualified objects; read each NPZ shard at most twice.

    Sampling units are explicit (object name, scale) pairs. Default scale .11 keeps
    the historical scene size; callers can supply another explicit scale list.
    Each v2 object's USD is its (object, scale) authored-mass asset of ``authored_mass`` (default
    DEFAULT_AUTHORED_MASS_DATASET, sharpa_functional_grasp_v3_mass) with its manifest's mass properties; the geometry
    stays v2's.
    DexCube retains its measured rows, uses the repository 6cm asset at scale1 (the cube's
    authored-mass values), and converts only the merged unit-cloud/rest heights by the dataset scale .06.
    """
    options.validate();dataset=Path(dataset).expanduser().resolve();v2=Path(v2).expanduser().resolve()
    authored_mass=Path(authored_mass or DEFAULT_AUTHORED_MASS_DATASET).expanduser().resolve()
    authored=read_authored_pairs(authored_mass)
    repository_root=Path(repository_root).expanduser().resolve()
    meta=json.loads((dataset/'meta.json').read_text())
    if meta.get('schema_version') != 2 or meta.get('training_target_field') != TARGET_FIELD:
        raise ValueError('Build requires the merged pregrasp/grasp dataset and its measured-grasp target field')
    joint_names=meta['joint_names']
    if len(joint_names)!=22 or len(set(joint_names))!=22:
        raise ValueError('Dataset must declare22 unique joint names')
    eligible=_eligible(v2,options,authored_mass/'rest_poses.npz')
    shards=sorted(dataset.glob('shard_*.npz'),key=_shard_identity)
    if not shards or len({_shard_identity(p) for p in shards})!=len(shards):
        raise ValueError('Dataset shard identities are empty or duplicated')
    counts=Counter()
    for path in shards:
        with np.load(path,allow_pickle=False) as data:
            if data['joint_names'].tolist()!=joint_names or TARGET_FIELD not in data.files:
                raise ValueError(f'Shard joint order or measured-grasp field differs: {path.name}')
            names,index,scale,mask=_membership(data,options)
            for local,name in enumerate(names.tolist()):
                rows=mask & (index==local)
                cube_token=float(np.float32(DEX_CUBE_EDGE_M))
                if name == 'dex_cube' and cube_token in {float(np.float32(s)) for s in options.scales}:
                    if np.any(scale[rows] != cube_token):
                        raise ValueError('Merged DexCube rows must have dataset scale .06')
                    entry=_cube_entry(data,local,options)
                    if entry is not None:
                        key=(name,cube_token)
                        if key in eligible and eligible[key] != entry:
                            raise ValueError('DexCube object metadata differs across source shards')
                        eligible[key]=entry
                for token,count in zip(*np.unique(scale[rows],return_counts=True),strict=True):
                    key=(name,float(token))
                    if key in eligible:counts[key]+=int(count)
    candidates=[key for key,count in counts.items() if count>=options.grasps_per_object]
    selected=nested_objects(candidates,options.objects,options.seed)
    chunks={key:[] for key in selected};clouds={};sources=[]
    for path in shards:
        with np.load(path,allow_pickle=False) as data:
            names,index,scale,mask=_membership(data,options)
            local_of={name:i for i,name in enumerate(names.tolist())}
            wanted=[key for key in selected if key[0] in local_of]
            if not wanted:continue
            position=data['palm_position_object_m'];quaternion=data['palm_quaternion_object_xyzw'];hand=data[TARGET_FIELD]
            for value,width in ((position,3),(quaternion,4),(hand,22)):
                if value.shape!=(len(index),width) or value.dtype!=np.float32:
                    raise ValueError(f'Merged pose array shape/dtype differs: {path.name}')
            points=data['points']
            if points.shape!=(len(names),2048,3):raise ValueError('Dataset cloud shape differs')
            shard_index=_shard_identity(path)
            for key in wanted:
                local=local_of[key[0]];rows=np.flatnonzero(mask & (index==local) & (scale==key[1]))
                if not len(rows):continue
                labels=(np.int64(shard_index)<<np.int64(32))+rows.astype(np.int64)+1
                chunks[key].append((labels,position[rows],quaternion[rows],hand[rows]))
                if key in clouds and not np.array_equal(clouds[key],points[local]):
                    raise ValueError('Object cloud differs across source shards')
                clouds[key]=np.array(points[local],copy=True)
            sources.append({'shard':path.name,'sha256':sha256_file(path)})
    objects=[];columns={k:[] for k in ('target_id','object_slot','palm_position_object_m','palm_quaternion_object_xyzw','hand_q_rad',
                                       'rest_quaternion_xyzw','rest_height_m','top_height_m')};selected_sources=[]
    for slot,key in enumerate(selected):
        entry=eligible[key];labels,pos,quat,hand=[np.concatenate([part[k] for part in chunks[key]]) for k in range(4)]
        source_scale=entry.get('dataset_scale',entry['scale'])
        picks=farthest_grasps(pos,quat,hand,labels,options.grasps_per_object,object_scale=source_scale,options=options)
        name=entry['name'];cube=name=='dex_cube'
        if cube:
            root=repository_root;root_name='repository'
            usd=root/'assets/objects/dex_cube/dex_cube_6cm.usda'
            geometry=root/'assets/objects/dex_cube/dex_cube_6cm.npz'
            if not usd.is_file():raise FileNotFoundError(f'{root_name} assets missing for {name}')
            asset={'usd':{'root':root_name,'path':usd.relative_to(root).as_posix(),'sha256':sha256_file(usd)},
                   **cube_mass_fields(DEX_CUBE_EDGE_M)}
        else:
            root_name='v2';geometry=v2/'geometry'/f'{name}.npz'
            if key not in authored:raise FileNotFoundError(f'No authored-mass asset of {name} at scale {key[1]}')
            asset=authored_object_fields(authored_mass,authored[key])
        if not geometry.is_file():raise FileNotFoundError(f'{root_name} assets missing for {name}')
        geometry_spec,_=derive_geometry(geometry,entry['scale'],clouds[key],cache=cache,cube=cube)
        object_key=f"{name}__s{source_scale:.8g}"
        objects.append({'slot':slot,'object_key':object_key,**asset,
            'geometry':geometry_spec,**{k:entry[k] for k in ('scale','volume_m3','spawn_clearance_m')},
            'scene_profile':{'binding':'dataset_registry','source_object_name':name,'usable_rest_indices':entry['usable_rest_indices'],
                             'usable_rest_quaternions_xyzw':entry['usable_rest_quaternions_xyzw'],'usable_rest_heights_m':entry['usable_rest_heights_m']}})
        if cube:
            objects[-1]['scene_profile'].update(
                dataset_scale=source_scale,dataset_scale_token=key[1],
                geometry_adapter='merged_unit_cube_to_repository_6cm',
                volume_source='merged.object_volume_m3_x_0.06^3',
                rest_source='merged.rest_quat_xyzw_and_rest_height')
        for i in picks:
            label=int(labels[i]);columns['target_id'].append(label);columns['object_slot'].append(slot)
            columns['palm_position_object_m'].append(pos[i]);columns['palm_quaternion_object_xyzw'].append(quat[i]);columns['hand_q_rad'].append(hand[i])
            # Every target of the build rests on its object's pinned default rest pose.
            for k in ('rest_quaternion_xyzw','rest_height_m','top_height_m'):columns[k].append(entry[k])
            selected_sources.append({'target_id':label,'shard':f'shard_{label>>32:03d}.npz','row':(label & ((1<<32)-1))-1,'object_key':object_key})
    arrays={k:np.asarray(v,dtype=np.int64 if k in ('target_id','object_slot') else np.float64) for k,v in columns.items()}
    arrays['target_slot']=np.arange(len(arrays['target_id']),dtype=np.int64)
    filters={**asdict(options),'object_sampling_unit':'object_name_and_scale','eligibility':'train_scale_and_a_usable_rest_mode_of_the_lenient_rule',
             'target_field':TARGET_FIELD,'completion':'done_is_generation_complete_only','fps_metric':'position/object_scale,SO3_radians,joint_RMS_radians',
             'fps_first':'minimum_SHA256(seed,source_label)','fps_ties':'lowest_source_label','rest_pose':'pinned_default_rest_index'}
    if any(obj['scene_profile']['source_object_name']=='dex_cube' for obj in objects):
        filters['dex_cube_exception']={'source':'merged_dataset_metadata','dataset_scale':DEX_CUBE_EDGE_M,
                                     'asset_scale':1.0,'asset':'repository_6cm','volume':'object_volume_m3_x_dataset_scale_cubed',
                                     'rest':'six_source_face_orientations','spawn_clearance_m':0.0}
    metadata={'schema':SCHEMA,'joint_names':joint_names,'objects':objects,'filters':filters,'seed':options.seed,'parent_digest':None}
    provenance=[{'producer':'target_set build','inputs':{'dataset':str(dataset),'meta_sha256':sha256_file(dataset/'meta.json'),'upstream_revision':meta.get('sources',{}).get('upstream_revision'),
                  'object_registry_sha256':sha256_file(v2/'objects.npz'),'rest_pose_registry_sha256':sha256_file(authored_mass/'rest_poses.npz'),
                  'authored_mass_manifest_sha256':sha256_file(authored_mass/'manifest.json'),'shards':sources,'selected_rows':selected_sources},
                 'parameters':filters}]
    roots={AUTHORED_MASS_ROOT:str(authored_mass),'derived':str(cache.root)}
    if any(obj['usd']['root']=='repository' for obj in objects):roots['repository']=str(repository_root)
    return TargetSet.create(metadata,arrays,asset_roots=roots,provenance=provenance)
