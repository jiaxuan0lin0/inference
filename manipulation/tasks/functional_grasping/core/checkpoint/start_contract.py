"""Checkpoint identity for starts drawn from settled poses and wrap tables."""
from .shared_contract import checkpoint_sha256, random_open_hand_start
from ..mdp.settled_poses import settled_pose_bank_path


def settled_wrap_start(params, *, kind, wrap_share):
    """The start identity (core/mdp/settled_wrap.py): per episode one of the target's wrap rows with probability
    ``wrap_share``, else the hover start (11-08 fix of the per-resting-pose reading, a new ``kind`` and
    ``wrap_selection``, so checkpoints of the old rule are refused)."""
    hover = random_open_hand_start(params).value
    hover.pop("object_yaw_range_rad")
    hover.pop("object_xy_offset_m")
    wrap_digest = params.get("wrap_start_table_sha256")
    bank_digest = params.get("settled_pose_bank_sha256")
    table = params.get("wrap_start_table_path")
    has_wrap = table is not None or wrap_digest is not None
    value = {"kind": kind if has_wrap else "random_open_hand_start"}
    if has_wrap:
        value["wrap_share"] = float(wrap_share)
        value["wrap_selection"] = "target_row_with_wrap_share_object_rests_in_its_pose_else_independent_hover"
        value["wrap_start_table_sha256"] = (
            checkpoint_sha256(settled_pose_bank_path(table)) if wrap_digest is None else wrap_digest
        )
    value.update({
        "settled_pose_bank_sha256": (
            checkpoint_sha256(settled_pose_bank_path(params["settled_pose_bank_path"]))
            if bank_digest is None else bank_digest
        ),
        "dataset_rest_pose_share": float(params["dataset_rest_pose_share"]),
        "object_yaw_range_rad": [float(v) for v in params["object_yaw_range_rad"]],
        "object_xy_offset_m": float(params["object_xy_offset_m"]),
        "hover": hover,
    })
    return value
