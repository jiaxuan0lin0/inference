"""Complete native TargetSet CLI: import, inspect, subset, build and derive."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from .authored_mass import DEFAULT_AUTHORED_MASS_DATASET
from .build import DEFAULT_DATASET, BuildOptions, build_dataset
from .derive_backend import NativeToolBackend, bind_controls
from .derive_dataset import PREFIX, assemble_dataset, derive_dataset_geometry, plan_jobs, run_jobs
from .derive_pose_pool import derive_from_pose_pool
from .derived_inputs import DerivedCache, KINDS, assemble, import_derived, subset_bundle
from .import_manifest import import_manifest, joint_names_from_source
from .target_set import load, normalize_labels, validate_name

PROJECT_ROOT = Path(__file__).resolve().parents[5]


def _labels(text):
    try:
        return normalize_labels([int(piece.strip()) for piece in text.split(",")])
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError("Use unique positive int64 labels separated by commas") from error


def _kind(text):
    value = text if text.startswith(PREFIX) else PREFIX + text
    if value not in KINDS:
        raise argparse.ArgumentTypeError("Unsupported derived kind")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    imp = commands.add_parser("import-manifest", help="Import a frozen manifest without changing its targets or assets.")
    imp.add_argument("manifest", type=Path)
    imp.add_argument("--source-root", type=Path, required=True, help="Source repository of this imported manifest.")
    imp.add_argument("--joint-source", type=Path)
    imp.add_argument("--implicit-object-json", type=Path)
    imp.add_argument("--name", required=True)
    imp.add_argument("--output-root", type=Path, required=True)
    imp.add_argument("--git", default="unknown")
    imp.add_argument("--v2-objects", type=Path, required=True, help="The v2 registry objects.npz (object volumes).")
    inspect = commands.add_parser("inspect", help="Inspect a native TargetSet.")
    inspect.add_argument("target_set", type=Path)
    inspect.add_argument("--verify-assets", action="store_true")
    sub = commands.add_parser("subset", help="Write an explicit ordered subset with parent provenance.")
    sub.add_argument("target_set", type=Path)
    sub.add_argument("--targets", type=_labels, required=True)
    sub.add_argument("--name", required=True)
    sub.add_argument("--output-root", type=Path, required=True)
    build = commands.add_parser("build", help="Build targets from the merged pregrasp/grasp dataset.")
    build.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    build.add_argument("--v2", type=Path, required=True, help="Object eligibility, volume, rest poses and geometry.")
    build.add_argument("--authored-mass", type=Path, default=DEFAULT_AUTHORED_MASS_DATASET,
                       help="The (object, scale) authored-mass USDs and their manifest (sharpa_functional_grasp_v3_mass).")
    build.add_argument("--objects", type=int, default=50)
    build.add_argument("--grasps-per-object", type=int, default=1)
    build.add_argument("--seed", type=int, default=42)
    build.add_argument("--scales", type=float, nargs="+", default=[.11])
    build.add_argument("--max-volume-m3", type=float)
    build.add_argument("--max-palm-shift-mm", type=float)
    for name in ("position", "orientation", "joint"):
        build.add_argument("--" + name + "-weight", type=float, default=1.)
    build.add_argument("--name", required=True)
    build.add_argument("--output-root", type=Path, required=True)
    build.add_argument("--cache-root", type=Path, required=True)
    derive = commands.add_parser("derive", help="Import, subset, or build derived inputs; derive new targets from a certified pose pool.")
    derive.add_argument("--target-set", type=Path, required=True)
    derive.add_argument("--kind", type=_kind, choices=KINDS, help="Required except for --from-pose-pool.")
    sources = derive.add_mutually_exclusive_group(required=True)
    sources.add_argument("--source", type=Path, help="Existing native or lossless-import source artifact.")
    sources.add_argument("--parent-bundle", type=Path, help="Reuse a parent's per-member cache entries.")
    sources.add_argument("--dataset", type=Path, help="Build from the exact merged dataset rows.")
    sources.add_argument("--from-pose-pool", type=Path, help="Create a new parent-bound TargetSet and search starts from certified endpoints.")
    derive.add_argument("--parent-target-set", type=Path)
    derive.add_argument("--targets", type=_labels, help="Selected target labels for --from-pose-pool.")
    derive.add_argument("--name", help="Name of the new TargetSet for --from-pose-pool.")
    derive.add_argument("--output-root", type=Path, help="TargetSet destination for --from-pose-pool.")
    derive.add_argument("--cache-root", type=Path, required=True)
    derive.add_argument("--bundle", type=Path, help="Required for imported/subset artifacts or --from-pose-pool.")
    derive.add_argument("--output", type=Path, required=True)
    derive.add_argument("--settled-pose-bank", type=Path)
    derive.add_argument("--parameters-json", default="{}")
    derive.add_argument("--v2", type=Path, help="Required for dataset geometry.")
    derive.add_argument("--controls", type=Path, help="Captured runtime controls and explicit acceptance settings.")
    derive.add_argument("--work", type=Path, help="Runtime reports; defaults beside --output.")
    derive.add_argument("--device", default="cuda:0")
    derive.add_argument("--num-envs", type=int, default=64)
    derive.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if args.command in ("import-manifest", "subset", "build"):
        validate_name(args.name)
    if args.command == "import-manifest":
        source = args.joint_source or args.source_root / "manipulation/robots/sharpa_common.py"
        implicit = json.loads(args.implicit_object_json.read_text()) if args.implicit_object_json else None
        target = import_manifest(args.manifest, source_root=args.source_root,
            joint_names=joint_names_from_source(source), registry=args.v2_objects, implicit_object=implicit,
            git=args.git)
        target = target.write(args.output_root / f"{args.name}-{target.digest[:12]}")
    elif args.command == "subset":
        parent = load(args.target_set)
        target = parent.subset(args.targets, provenance=[{"producer": "target_set subset",
            "inputs": {"parent": parent.digest}, "parameters": {"target_ids": list(args.targets)}}])
        target = target.write(args.output_root / f"{args.name}-{target.digest[:12]}")
    elif args.command == "inspect":
        target = load(args.target_set)
        if args.verify_assets:
            for slot in range(len(target.metadata["objects"])):
                target.resolve_asset(slot, "usd")
                if target.metadata["objects"][slot]["geometry"] is not None:
                    target.resolve_asset(slot, "geometry")
    elif args.command == "build":
        options = BuildOptions(objects=args.objects, grasps_per_object=args.grasps_per_object, seed=args.seed,
            scales=tuple(args.scales), max_volume_m3=args.max_volume_m3, max_palm_shift_mm=args.max_palm_shift_mm,
            position_weight=args.position_weight, orientation_weight=args.orientation_weight, joint_weight=args.joint_weight)
        target = build_dataset(args.dataset, v2=args.v2, cache=DerivedCache(args.cache_root),
                               options=options, repository_root=PROJECT_ROOT, authored_mass=args.authored_mass)
        target = target.write(args.output_root / f"{args.name}-{target.digest[:12]}")
    else:
        target = load(args.target_set); cache = DerivedCache(args.cache_root)
        if not args.from_pose_pool and any(value is not None for value in (args.targets, args.name, args.output_root)):
            parser.error("--targets, --name and --output-root belong to --from-pose-pool")
        if args.from_pose_pool:
            if args.kind not in (None, PREFIX + "search_start_table"):
                parser.error("--from-pose-pool produces derived_input/search_start_table")
            if args.name is None or args.output_root is None or args.bundle is None:
                parser.error("--from-pose-pool requires --name, --output-root and --bundle")
            validate_name(args.name)
            parent = target
            target, header = derive_from_pose_pool(args.from_pose_pool, parent, cache=cache,
                bundle=args.bundle, output=args.output, target_ids=args.targets)
            target = target.write(args.output_root / f"{args.name}-{target.digest[:12]}")
            result = {"kind": "target_set", "path": str(target.path), "digest": target.digest,
                      "parent_digest": parent.digest, "start_table": str(args.output), "start_table_digest": header.digest}
        else:
            if args.kind is None:
                parser.error("This derive source requires --kind")
            if args.source or args.parent_bundle:
                if args.bundle is None:
                    parser.error("Imported/subset artifacts require --bundle")
                parameters = json.loads(args.parameters_json)
                if not isinstance(parameters, dict):
                    parser.error("--parameters-json must be a JSON object")
                if args.source:
                    bundle = import_derived(args.source, target, kind=args.kind, cache=cache,
                                            output=args.bundle, parameters=parameters)
                else:
                    if args.parent_target_set is None:
                        parser.error("--parent-bundle requires --parent-target-set")
                    parent = load(args.parent_target_set)
                    bundle = subset_bundle(args.parent_bundle, parent, target, output=args.bundle, kind=args.kind)
                header = assemble(bundle, target, cache=cache, output=args.output, settled_pose_bank=args.settled_pose_bank)
                if header.kind != args.kind:
                    raise ValueError("Requested derived kind differs from parent bundle")
                result = {"kind": header.kind, "digest": header.digest, "target_set": header.target_set,
                          "bundle": str(bundle), "output": str(args.output)}
            elif args.kind == PREFIX + "geometry":
                if args.v2 is None:
                    parser.error("Dataset geometry requires --v2")
                entries = derive_dataset_geometry(target, args.dataset, v2=args.v2,
                    repository_root=PROJECT_ROOT, cache=cache)
                result = {"kind": args.kind, "target_set": target.digest,
                    "components": {key: {"geometry": value[0], "key": value[1].key} for key, value in entries.items()}}
                args.output.parent.mkdir(parents=True, exist_ok=True)
                data = json.dumps(result, indent=2) + "\n"
                if args.output.exists() and args.output.read_text() != data:
                    raise FileExistsError("Refusing to overwrite a different geometry component manifest")
                args.output.write_text(data)
            else:
                if args.controls is None:
                    parser.error("Dataset simulation/table checks require --controls")
                controls = bind_controls(args.kind, json.loads(args.controls.read_text()),
                                         source_root=PROJECT_ROOT, overlay_root=PROJECT_ROOT)
                jobs = plan_jobs(target, args.dataset, kind=args.kind, controls=controls, settled_bank=args.settled_pose_bank)
                work = args.work or args.output.parent / (args.output.stem + "_reports")
                work.mkdir(parents=True, exist_ok=True)
                (work / "bound_controls.json").write_text(json.dumps(controls, indent=2) + "\n")
                if args.plan_only:
                    result = {"kind": args.kind, "target_set": target.digest, "execute": False,
                        "components": [{"member": job.member, "key": job.key} for job in jobs]}
                else:
                    backend = NativeToolBackend(target_set=target, dataset=args.dataset, source_root=PROJECT_ROOT,
                        overlay_root=PROJECT_ROOT, work=work, device=args.device, num_envs=args.num_envs,
                        settled_bank=args.settled_pose_bank)
                    entries = run_jobs(jobs, cache=cache, backend=backend)
                    header = assemble_dataset(target, jobs, entries, output=args.output, settled_bank=args.settled_pose_bank)
                    result = {"kind": args.kind, "target_set": target.digest, "digest": header.digest, "output": str(args.output)}
        print(json.dumps(result, sort_keys=True))
        return 0
    print(json.dumps({"kind": "target_set", "digest": target.digest, "path": str(target.path),
        "targets": len(target.target_ids), "target_ids": target.target_ids,
        "objects": [obj["object_key"] for obj in target.metadata["objects"]],
        "parent_digest": target.metadata["parent_digest"]}, sort_keys=True))
    return 0
