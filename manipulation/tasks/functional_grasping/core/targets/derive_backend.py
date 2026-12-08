"""Native tool protocol for batched dataset derivation.

The subprocess executes the real Isaac Lab tools. Tests may inject a process
executor to test the protocol; those results do not certify physics.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

from ..artifacts import content_digest
from .derive_dataset import DeriveJob, PREFIX, plan_jobs, validate_controls
from .target_set import load, sha256_file

TOOL_PATHS = {
    "search_start_table": "scripts/functional_grasping/pose_search/derive_dataset_starts.py",
    "wrap_start_table": "scripts/functional_grasping/contact/derive_dataset_wrap.py",
    "settled_pose_bank": "scripts/functional_grasping/build_settled_bank.py",
    "table_feasibility": "scripts/functional_grasping/table_feasibility.py",
}


def implementation_contract(source_root, overlay_root):
    """Bind code affecting defaults, dynamics, hand geometry and this adapter."""
    roots = {"native": Path(source_root), "overlay": Path(overlay_root)}
    manifest = {}
    for label, root in roots.items():
        prefixes = ("manipulation/tasks/functional_grasping", "manipulation/robots") if label == "native" else (
            "manipulation/tasks/functional_grasping/core/targets", "scripts/functional_grasping")
        for prefix in prefixes:
            for path in sorted((root / prefix).rglob("*.py")):
                manifest[label + "/" + str(path.relative_to(root))] = sha256_file(path)
        if label == "native":
            # Hand geometry and contact classification also depend on immutable
            # non-Python inputs; object USD/geometry hashes are already per-job.
            for prefix in ("assets/sharpa_wave", "assets/sharpa_floating", "assets/materials"):
                for path in sorted((root / prefix).rglob("*")):
                    if path.is_file():
                        manifest[label + "/" + str(path.relative_to(root))] = sha256_file(path)
            for relative in (
                "manipulation/tasks/functional_grasping/core/sensing/data/palmar_contact_surfaces.json",
                "manipulation/tasks/functional_grasping/stages/pose_search/data/hand_collision_hulls.json",
            ):
                path = root / relative
                if path.is_file():
                    manifest[label + "/" + relative] = sha256_file(path)
    if not any(key.startswith("native/") for key in manifest) or not any(key.startswith("overlay/") for key in manifest):
        raise ValueError("Both native and overlay implementation sources are required")
    return {"sha256": content_digest(manifest), "files": manifest}


def bind_controls(kind, controls, *, source_root, overlay_root):
    """Attach exact current implementation identities before planning/cache lookup."""
    name = kind.removeprefix(PREFIX)
    tool = TOOL_PATHS[name]
    controls = dict(controls)
    controls["runtime_contract_sha256"] = implementation_contract(source_root, overlay_root)["sha256"]
    controls["builder"] = {"entrypoint": tool, "sha256": sha256_file(Path(overlay_root) / tool)}
    return validate_controls(kind, controls)


def read_request(path, *, source_root, overlay_root, kind):
    """Reject edited sources, stale sets and malformed jobs before simulator work."""
    request = json.loads(Path(path).read_text())
    if not isinstance(request, dict) or request.get("schema") != "native_dataset_derive_request" or request.get("version") != 1:
        raise ValueError("Not a native dataset derivation request")
    target = load(request["target_set"])
    if request["target_digest"] != target.digest or request["kind"] != kind:
        raise ValueError("Derivation request target/kind differs")
    if type(request.get("num_envs")) is not int or request["num_envs"] < 1:
        raise ValueError("Derivation request requires a positive environment count")
    jobs = tuple(DeriveJob(**record) for record in request["jobs"])
    if not jobs or len({job.member for job in jobs}) != len(jobs) or any(job.kind != kind for job in jobs):
        raise ValueError("Derivation request has missing, duplicate or mixed-kind jobs")
    controls = jobs[0].parameters
    if any(job.parameters != controls for job in jobs):
        raise ValueError("A batch must use identical controls")
    if bind_controls(kind, controls, source_root=source_root, overlay_root=overlay_root) != controls:
        raise ValueError("Derivation source implementation changed")
    expected = {obj["object_key"]: target.object_content(slot) for slot, obj in enumerate(target.metadata["objects"])} if jobs[0].scope == "object" else {
        label: target.target_content(slot) for slot, label in enumerate(target.target_ids)}
    for job in jobs:
        scope = "object" if kind == PREFIX + "settled_pose_bank" else "target"
        if job.scope != scope or job.inputs.get(scope) != expected.get(job.member):
            raise ValueError("Derivation request member content differs")
    if content_digest(request["jobs"]) != request["jobs_digest"]:
        raise ValueError("Derivation request jobs digest differs")
    fresh = {job.member: job for job in plan_jobs(target, request["dataset"], kind=kind,
        controls=controls, settled_bank=request["settled_bank"])}
    if any(asdict(job) != asdict(fresh[job.member]) for job in jobs):
        raise ValueError("Derivation request differs from current verified source rows")
    return request, target, jobs


def write_results(path, request, jobs, results):
    if set(results) != {job.member for job in jobs}:
        raise ValueError("Backend result membership differs")
    document = {"schema": "native_dataset_derive_results", "version": 1,
                "jobs_digest": request["jobs_digest"], "target_digest": request["target_digest"],
                "results": [{"member": job.member, "result": results[job.member]} for job in jobs]}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class NativeToolBackend:
    """One process per missing-member batch, with per-member cache handled upstream."""

    def __init__(self, *, target_set, dataset, source_root, overlay_root, work, device,
                 num_envs=64, settled_bank=None, execute=subprocess.run):
        self.target_set = target_set
        self.dataset = Path(dataset)
        self.source_root = Path(source_root).resolve()
        self.overlay_root = Path(overlay_root).resolve()
        self.work = Path(work).resolve()
        self.device = str(device)
        self.num_envs = int(num_envs)
        self.settled_bank = None if settled_bank is None else Path(settled_bank).resolve()
        self.execute = execute
        if target_set.path is None or self.num_envs < 1:
            raise ValueError("Native tool backend requires a written TargetSet and positive environment count")

    def __call__(self, jobs):
        jobs = tuple(jobs)
        if not jobs:
            return {}
        kind = jobs[0].kind
        records = [asdict(job) for job in jobs]
        digest = content_digest(records)
        run = self.work / digest
        run.mkdir(parents=True, exist_ok=True)
        request_path, result_path = run / "request.json", run / "results.json"
        request = {"schema": "native_dataset_derive_request", "version": 1, "kind": kind,
                   "target_set": str(self.target_set.path), "target_digest": self.target_set.digest,
                   "dataset": str(self.dataset.resolve()), "settled_bank": None if self.settled_bank is None else str(self.settled_bank),
                   "jobs": records, "jobs_digest": digest, "num_envs": self.num_envs}
        request_path.write_text(json.dumps(request, indent=2, allow_nan=False) + "\n")
        read_request(request_path, source_root=self.source_root, overlay_root=self.overlay_root, kind=kind)
        # A previous crashed process must never supply this invocation's result.
        if result_path.exists():
            raise FileExistsError("Backend result already exists; use a fresh execution work directory")
        tool = self.overlay_root / TOOL_PATHS[kind.removeprefix(PREFIX)]
        command = [sys.executable, str(tool), "--derive-request", str(request_path),
                   "--derive-result", str(result_path), "--headless", "--device", self.device]
        environment = dict(os.environ)
        with (run / "tool.log").open("w") as log:
            self.execute(command, check=True, stdout=log, stderr=subprocess.STDOUT, env=environment, cwd=self.source_root)
        result = json.loads(result_path.read_text())
        if (result.get("schema") != "native_dataset_derive_results" or result.get("version") != 1
                or result.get("jobs_digest") != digest or result.get("target_digest") != self.target_set.digest):
            raise ValueError("Native tool returned results for another request")
        pairs = result.get("results", [])
        if not isinstance(pairs, list) or len(pairs) != len(jobs):
            raise ValueError("Native tool result count differs")
        outputs = {row["member"]: row["result"] for row in pairs}
        if len(outputs) != len(pairs) or set(outputs) != {job.member for job in jobs}:
            raise ValueError("Native tool returned duplicate or foreign members")
        return outputs
