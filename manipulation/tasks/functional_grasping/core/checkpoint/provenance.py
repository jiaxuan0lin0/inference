"""Deterministic checkpoint provenance, with no process forks or clock fields."""
from __future__ import annotations

import copy
from pathlib import Path


def git_revision() -> str | None:
    try:
        for root in Path(__file__).resolve().parents:
            entry = root / ".git"
            if not entry.exists():
                continue
            if entry.is_file():
                line = entry.read_text().strip()
                if not line.startswith("gitdir: "):
                    return None
                gitdir = (root / line[8:]).resolve()
            else:
                gitdir = entry
            common = gitdir
            if (gitdir / "commondir").is_file():
                common = (gitdir / (gitdir / "commondir").read_text().strip()).resolve()
            head = (gitdir / "HEAD").read_text().strip()
            if not head.startswith("ref: "):
                return head if len(head) in (40, 64) and all(c in "0123456789abcdef" for c in head.lower()) else None
            ref = head[5:]
            for directory in (gitdir, common):
                path = directory / ref
                if path.is_file():
                    return path.read_text().strip()
            packed = common / "packed-refs"
            if packed.is_file():
                for line in packed.read_text().splitlines():
                    if line and line[0] not in "#^":
                        revision, name = line.split(" ", 1)
                        if name == ref:
                            return revision
            return None
    except (OSError, ValueError):
        return None
    return None


def started(iteration: int) -> dict:
    return {"event": "started", "git": git_revision(), "iteration": iteration, "source": None}


def resumed(path, sha256, stage, iteration) -> dict:
    return {"event": "resumed", "git": git_revision(), "iteration": iteration,
            "source": {"path": str(path), "sha256": sha256, "stage": stage}}


def amended(path, sha256, iteration, amendments: dict) -> dict:
    return {"event": "amended", "git": git_revision(), "iteration": iteration,
            "source": {"path": str(path), "sha256": sha256}, "amendments": copy.deepcopy(amendments)}
