# Grasp continuation pool

The continuation pool supplies held states for each target while original reset
episodes continue to determine course promotion. It accepts only current-schema
`functional_grasping` checkpoints. Same-stage resume restores the course and the
pool; Contact initialization uses a current-format Contact checkpoint and starts
fresh Grasp course and pool state.

Each eligible original training episode offers at most one endpoint. Recording
requires the reference and prelift state, no drop or safety latch, current
possession and airborne readiness. The recorder keeps a fixed ring of
`endpoint_hold_s / control step + 1` states, the preceding held interval and the best
qualifying frame. Pool restarts do not produce further pool candidates.

At each PPO boundary every rank gathers its bounded candidate tensors. Merge
expires old entries, removes unknown targets and states passing every gate,
deduplicates fingerprints, orders newest entries first and selects a uniform
subset within an update. Each target retains at most `states_per_target` rows.
Selection ignores endpoint errors. Sampling draws only from the requested
target; an empty target receives an original reset. A restored state binds the
first gate it does not pass, at or above the target's current difficulty.

The simulator codec has an explicit ordered layout of 120 fields and 489
float32 columns. Column 198 stores `first_contact_latched`. The episode's target
id is no column (float32 is exact only up to 2^24; target ids reach 6.3e8): a
restore takes the pool row's int64 target and requires it to equal the target the
reset assigned. Integer and boolean fields must survive float32 exactly; the pool
checks every capture before each merge. Poses and the initial
object height are stored relative to each environment origin, so restoration
can move a state between environments. The codec restores robot/object poses
and velocities, joint position/velocity, lifecycle, tracker and controller
commands. The IK desired pose is rebuilt from the restored command. Only
selected environment indices are written.

A restored episode starts with a full time budget and cleared hold credit.
All 13 cumulative/reward ledgers rebase. Both controllers retain `_raw_actions`
storage although those buffers are excluded from capture. Missing listed
bindings and unclassified per-environment tensors are errors; aliases of
captured tensors and the declared static groups are classified explicitly.
MR-006 removes two unused contact-stage diagnostic exclusions, leaving 65
exclusions; it changes neither the then 121 columns nor the 13 rebased ledgers.
Simulator format 4 adds `tracker.episode_goal_index` to the exclusions (66).

Every environment but the smoothness lanes (`core/rl/smoothness_lanes.py`) is a
PPO training lane; the pool never records, restores or counts a smoothness lane.
Course evidence comes from the training lanes' stochastic episodes that start
from an original reset after the lane's previous episode ended; a continuation
restart cannot supply course evidence. Target hand
calibration at stage 8 uses the success holds of those episodes; frozen hand
bounds then tighten along the course.

The checkpoint header contains `stage`, the complete `contract`, component
`state` and explicit `provenance`. Grasp state sections are `course` and
`continuation_pool`, alongside the core sections. Pool component version 9
stores simulator format 4 and the explicit layout. Resume requires
whole-contract equality; the explicit amendments (`course.level`,
`course.target_levels`, `course.ema_alpha`, `reset_promotion_evidence`) record an
`amended` provenance event. Changed endpoint-margin rates or reward weights are
refused.

Contact initialization matches shared action, exploration, control, point-cloud
and actor input contracts. Named critic columns preserve policy, feedforward
command, pose progress, hand progress and point features. The hand gate and
three Grasp context columns start at zero; Contact context columns are dropped.
The same mapping applies exactly to Adam moments. Iteration and hand-command
smoothness state continue. No previous model format is loaded or converted.

The configuration is `GraspRunnerCfg.continuation_pool`; its fields are
`original_reset_share`, `states_per_target`, `candidates_per_update`,
`endpoint_hold_s`, `max_state_age_updates` and `recording_envs`. Metrics use
`continuation_pool_pool_states`, `continuation_pool_pool/<target>/*`,
`continuation_pool_source_*`, `continuation_pool_yield/*`,
`continuation_pool_time/*` and `ContinuationPool/<target>/<tick>/<source>/*`.
Episode groups sum counts over ranks before calculating means.

`scripts/functional_grasping/grasp/validate_continuation_pool.py` checks real
physics, the promotion gate (complete stochastic original batches, no pool
restart in the gate), pool admission/restarts, expiry and exact pool reload.
Start with 64–128 environments on a compute allocation. Its per-rank JSON must
report `complete: true`. `--require-pool` additionally requires a policy that
reaches held states. `watch_metrics.py` reads completed TensorBoard iterations without
changing training. `continuation_pool_guardian.py` recognizes only complete
new-format Grasp checkpoints before an explicitly invoked submission loop.
