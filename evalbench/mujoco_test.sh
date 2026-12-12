#!/usr/bin/env bash
# The MuJoCo test (inference/README.md): our policy on frozen T50 episodes under one observation tier.
#
#   EVALBENCH_DATA=<mujoco_test> bash evalbench/mujoco_test.sh <checkpoint> <perception> <out> [runner args ...]
#
# perception: gt | gt_noise | fp_oracle_mask (also FOUNDATIONPOSE=<FoundationPose checkout>, CAMERAS=1|2, default 2).
# IDS: the episode subset (default $EVALBENCH_DATA/ids/gate6.ids.jsonl; IDS=all runs the whole manifest).
# LANES (default 6) lanes in one process; DEVICE (default cuda:0); BLOCK the SAPG block (default 2).
# Runner args, e.g. --horizon 60 --limit 2 --video 2 (python -m evalbench.runner.cli --help).
set -euo pipefail

CHECKPOINT=$1 PERCEPTION=$2 OUT=$3
shift 3
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$(cd "${EVALBENCH_DATA:?set EVALBENCH_DATA to the mujoco_test bundle}" && pwd)"
IDS="${IDS:-$DATA/ids/gate6.ids.jsonl}"
LANES="${LANES:-6}" DEVICE="${DEVICE:-cuda:0}" BLOCK="${BLOCK:-2}"

# The training's rest-mode target set: the stage's configuration loads it by name from the training code's target-set
# directory at import (core/targets/target_set.py TARGET_SET_ROOT), so the bundle's copy is linked there.
TRAINING_SET=newton_pilot100x10_restmodes-b3b6140214ef
mkdir -p "$ROOT/manipulation/tasks/functional_grasping/data/target_sets"
ln -sfn "$DATA/target_sets/$TRAINING_SET" "$ROOT/manipulation/tasks/functional_grasping/data/target_sets/$TRAINING_SET"

METHOD=$(cat <<EOF
{"checkpoint": "$CHECKPOINT", "device": "$DEVICE", "block": $BLOCK, "name": "rl_block$BLOCK",
 "shape_table": "$DATA/tables/policy_shape_table.pt", "point_tokens": "$DATA/tables/point_token_table.npz"}
EOF
)
PERCEPTION_KWARGS=""
if [ "$PERCEPTION" = "fp_oracle_mask" ]; then
  PERCEPTION_KWARGS=", \"foundationpose\": {\"root\": \"${FOUNDATIONPOSE:?set FOUNDATIONPOSE to the FoundationPose checkout}\", \"cameras\": ${CAMERAS:-2}}"
fi
STACK="{\"static\": \"$DATA/scene/static.pt\", \"objects\": \"$DATA/scene/objects.pt\", \"lanes\": $LANES, \"device\": \"$DEVICE\"$PERCEPTION_KWARGS}"
SUBSET=()
[ "$IDS" = "all" ] || SUBSET=(--ids "$IDS")

export EVALBENCH_DATA="$DATA" PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" MUJOCO_GL="${MUJOCO_GL:-egl}"
exec python -m evalbench.runner.cli --manifest "$DATA/manifests/T50.jsonl" "${SUBSET[@]}" --method rl \
  --method-kwargs "$METHOD" --stack evalbench.stack.batched:make_stack --stack-kwargs "$STACK" --out "$OUT" \
  --lanes 1 --perception "$PERCEPTION" --lift deployable --judge endpoint --secondary native "$@"
