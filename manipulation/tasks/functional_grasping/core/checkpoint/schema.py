"""The current training checkpoint layout and its structural validation."""
from __future__ import annotations

import math
from dataclasses import dataclass

# 38 (11-20/21, the FR3 + DR + C3 release): the absolute lift command H_abs = z_grasp + U(1, 15 cm) as an actor input
# from stage 0; the object-pose age age_s as an actor input and the tracking-loss sensing state (family A); the pool
# codec v14 (the live Contact certificate window, z_grasp, the sensing state); the pool's age floor; the configured
# table-height range in the contract.
# 51 (11-21): the critic's sim-truth hand-object geometry (hand_object_geometry_true: the token snapshot of the
# simulated state through the critic's own attention readout); above 50, the critic-geometry line's own number.
# 52 (11-21): the continuation pool's LSTM burn-in (K = 16 through the current networks at a restore; the
# rows in a latest-only file next to the checkpoints, 256 per target; feat/pool-burnin-20261121) with the above.
# 53 (11-21): the AdjustOnTable lift command's columns pass the running normalizer (actor and both critic copies)
# instead of the raw tail; the normalizer is wider by those columns.
# 54 (11-21): every model input live from stage 0's first step passes the running normalizer (the feed-forward command,
# the object shape and the critic's remaining time, dH, rise, hand joint reading, sensing and physics draws); the
# columns a course stage or a latch gates stay raw.
# 55 (11-22): the AdjustOnTable lift command's third column, the signed remaining rise clip((H_abs - z_ee) / 0.15 m,
# -1, 1) (actor and both critic copies, running-normalized); every fused block after it one column later.
# 56 (11-22): the AdjustOnTable early lift - the ladder ends at the final stage 11 (the old 12.0; course v52 / v53), the
# height record pays from stage 0, stages 0-10 end after a 2 s post-success window (the critic's lift_context gains its
# remaining fraction), no drop ending or table-return cost; continuation pool v15. Never trained.
# 57 (11-22): the window removed (every success ends its episode; lift_context back to its six columns), the height
# record replaced by the two-sided height potential (its own potential ledger), a success with a failure on its step is
# a failure.
# 58 (11-23, exp/fr3-nodes-20261123 on a11d6bef): exp/way-potential-20261122's guidance on the formal FR3 line, on
# by default - the reference-contact term's free_way_v2 fingertip row distance (detour excess from a per-target grid
# table, the segment-entry lookup outside its box; the kept_endpoint contract records the rule and the table's
# sha256), the palm switch max_fingertip_way_excess_v2 (the pose potential's position error lengthened by the largest
# fingertip excess at the frozen stages 8.1-11) and the finger-node hand term (way branch schema 53-56).
# 59 (11-23, exp/fr3-nodes-20261123): the 10-stage course (stages 1-10, one geometric band per stage shared by the palm
# and every finger node, S2 only at stage 10; no stage 0, 8.0, 8.1 or hand ticks; course snapshot v54 / v55), the
# reference-contact term N / K and its preview U removed, the palm way excess off, the Contact certificate and its
# critic context gone (continuation codec v15); from d0352d21 on the pose potential's palm error lengthened again by the
# hand detour excess (2283ec7d: max(e_pos, Xh) at every stage).
# 60 (11-23, exp/fr3-nodes-20261123): the kl_b3 study's command filter (024e0fd9 on a11d6bef, there schema 58;
# core/control/command_filter.py, w = 0.5) on the per-step bounded requests of the hand (joint target, feed-forward)
# and the FR3 arm (joint speed, before the acceleration limiter); the hand / wrist mean high-pass scores the executed
# requests; the AdjustOnTable pool rows carry the filter states (continuation codec v16).
# 61 (11-23, exp/fr3-nodes-20261123): the hand form settled with the user - the hand column 4 p(mean W) + 4 p(max W) +
# 4 p(Xh) + mean q(theta) + min q(theta) (Xh the largest node detour), the direction added (no proximity weight), paid
# as it is (hand reward weight 1; until then 4 x 0.5 (P + D)); the credit ledger's bound the hand column's maximum 15.648.
# 62 (11-23, exp/fr3-nodes-20261123): the hand shaping over the five distal pads only (Xh over the same pads, also in the
# wrist's max(e, Xh)) plus the joint-angle hand potential at HAND_JOINT_WEIGHT; the gate stays the 14-node check.
# 63 (11-23, exp/fr3-nodes-20261123): the gate checks 15 nodes - the 14 and the gate-only thumb metacarpal (its straight
# distance to its reference-grasp ball centre and its link rotation in the stage bands), live and for the pool's stored
# states; the shaping stays the five pads plus the joint-angle potential at 0.5.
# 64 (11-24, exp/fr3-nodes-20261123): the course bands read constant reference errors (0.20 m, pi) instead of each
# episode's frozen copy, which the task state, the pool rows (continuation codec v17) and the logs no longer carry.
# 65 (11-24, exp/fr3-nodes-20261123): stage 0 (the Contact entry) again before stage 1 - the Contact certificate its
# success, Contact's 10 s, every stage's shaping - with its critic context (flag, certificate window); course snapshot
# v57.
# 66 (11-24, exp/fr3-nodes-20261123): three node sets - the hand position shaping (and Xh) over the 14 nodes, the
# direction shaping and the gate over the five distal pads; the gate-only thumb metacarpal removed; the gate nodes' own
# course band (finals 2 cm / 10 deg, the palm's 1 cm / 5 deg; the same references and geometric course) in every gate,
# margin, preparation bound (1.5 x), pool gate, log and critic column; the joint-angle hand weight 0.04 (the credit
# bound 15.697). Continuation codec v17 unchanged.
# 67 (11-24, exp/fr3-nodes-20261123): the stage-0 Contact certificate counts one loaded validated reference finger
# (CONTACT_ENTRY_POSSESSION_MIN_FINGERS); every other possession gate keeps two.
# 68 (11-24, exp/fr3-nodes-20261123): the finger angles from stage 8 - the gate nodes' angle band the per-stage table
# (pi through stage 7, 40 / 20 / 10 deg at stages 8 / 9 / 10, 10 deg at the final stage), the pads' direction shaping
# (w_dir 0 / 1) and the joint-angle potential (w_joint 0 / 0.5) per episode below / from stage 8, the two weights as
# critic columns (contact_stage_context); the credit bound 16.254. Continuation codec v17 unchanged.
# 69 (11-24, exp/fr3-nodes-20261123): the final stage split into stages 11 and 12 (the port of feat/fr3-next-20261123's
# b0938ebe / fcec8076): stage 11 the canonical final grasp held off the table for 0.2 s at any height, stage 12 (the
# course's end) the same at H_abs +- 1 cm; C 7.5 (1 + m_C) at both, P and the carried-weight record pay nothing, stage 11
# 7.5 + 7.5 m + 7.5 p, stage 12 15; the final stage's height progress after C instead of the height potential; 11 -> 12
# on the successes alone; the critic's lift column 1.0 / 1.1; course snapshot v59. Continuation codec v17 unchanged.
# 70 (11-24, exp/fr3-nodes-20261123): the endpoint margin grades the worst pad angle only from the episode's own stage 8 on
# (stage 7's margin, promotion share and next-tick criterion: palm and pad way only; the course rows' bit 3 'node_angle'
# set below stage 8); the stage contract's course.margin_node_angle. The pads' angle bands 40 / 32 / 25 deg at stages 8 /
# 9 / 10 (the final 25 deg, the preparation bound 37.5 deg, m_C's pad angle band = the final)); until then 40 /
# 20 / 10. Course snapshot v59 (its 'bands' text names the numbers), continuation codec v17 and every other part
# unchanged.
# 90 (11-25, exp/fr3-ladder-20261125, plan B; numbered apart from the other lines' 71-74): AdjustOnTable's in-episode
# band ladder replaces the per-target course - no course state section, snapshot, amendments or Contact transfer; no
# stage 0; 15 per band once per episode instead of the terminal bonuses and C's payment; the critic's ladder_context
# thermometer and the lift context's hold-window runs instead of the course progress, stage-0 and band-determined
# columns; continuation pool v16 (milestone candidates, row bands, donor bands). Fresh training only.
# 92 (11-25, exp/fr3-ladder-hold-20261125, plan B v2; numbered apart from the rope line's 91): bands 1-9 pass after 12
# consecutive full control intervals inside the band (per-band hold counters from the physics ticks' interval maxima and
# conjunction); the critic's ladder_context adds the nine hold columns [j > h] min(c_j / 12, 1) (20 columns); the
# continuation pool v17 (each row's candidate type). Fresh training only.
# 94 (11-25, on plan B v2 92 - 95 on the rope arm's 93; the user after arm R2 of the lift-fix line): the palm's final band
# 2 cm / 10 deg (was 1 cm / 5 deg; tolerances.PALM_FINAL_*) - bands 1-9 geometric from it, band 10 and bands 11 / 12's
# hold windows (at any height / at H_abs +- 1 cm) read it; C0 / P's bounds are the final bands themselves (was 1.5 x);
# the pads' 2 cm / 25 deg and their 40 / 32 / 25 deg table unchanged, the pose potential's scales unchanged (1 cm /
# 5 deg). Fresh training only.
# 96 (11-25, on plan B v2 94 - 97 on the rope arm's 95; the port of feat/authored-mass-20261125's 76): the objects'
# mass, centre of mass and inertia authored in their (object, scale) USDs from the printed solid
# (sharpa_functional_grasp_v3_mass; spawn scale 1, the v2 convex pieces without filler boxes) and recorded by TargetSet
# schema 3; the mass draw scales the authored inertia per unit mass, playback restores the authored values; the
# shared contract's object_mass and objects entries name them; the pilot is the TargetSet newton_pilot100x10_v3mass
# (its settled-pose bank, wrap starts, FR3 arm starts and grasp heights re-derived with the authored masses). Every
# other part unchanged. Fresh training only.
# 99 (11-25, exp/fr3-planc-20261125, plan C on 96 - numbered apart from the rope line's 97 and rope-lift's 98;
# PLAN_C_v2.md with appendix R2): AdjustOnTable's row ladder - arm
# layouts A (22 rows) / B (13 rows) with row 0 (reference S2 held 0.2 s) first and per-row flags, the strict sequential
# count with the unpaid start block, the finger part from the finger requirements, the geometric pad angle band (final
# 25 deg), the 0.15 s follower, the contact memory's coupling on the coupled rows, the reference recall 2Q and B3's K
# (reference_guidance.py), H at every row, the palm metric (wrist / six points); the critic's ladder_context from the
# layout (B 24, A 41 columns); the contract records the layout, the counting policy and the palm metric. Fresh training
# only.
# 101 (11-26, exp/fr3-b2-merge-20261126 on plan C's 99 - numbered apart from the rope line's 100; the port of
# feat/restmodes-per-target-20261125's 77 and its B1 follow-ups): the rest pose belongs to the target (TargetSet schema
# 4: per target the object's rest orientation, origin and top heights), so one object slot carries targets on several
# rest modes; the resets place each episode's object in its target's rest pose and keep its arm starts in that mode, the
# shared contract's objects entry no longer records rest poses (its targets entry's content digests do); the
# exact-quota object-balanced clone; start-type rule 乙 (the start type first, near among the object's near-capable rows,
# hover among all its rows). Fresh training only.
# 102 (11-26, exp/fr3-b2-merge-20261126 stage 2): AdjustOnTable is rank-local - every rank's target sampler, continuation
# pool and reference tables hold its own objects' targets; the model file's target_sampler section names every rank's
# checkpoint shard of that save point (rank_shards/it<N>_<token>.rank<r>of<W>.shard.pt: the rank's sampler and pool
# sections, generator states and its rows file rank_shards/continuation_pool_rows_it<N>_<token>.rank<r>.pt, by sha256);
# pool section v19. Fresh training only.
# 103 (11-26, exp/fr3-pland-20261126 on 101 - numbered apart from 8f's stage 2 (rank localization) 102; PLAN_D.md
# with its addendum B): AdjustOnTable's ladder counts the nested rows of a segment in parallel and pays them at once
# (the deepest 7.5 + 7.5 m, the rows passed with it 15 each), the finger rows and the final hold carry the S2 gate, the
# final hold counts like them, the reference-reachable row after row 0 and P are their own rows; its guidance
# 6 / (1 + D / 5 cm); after C B3's load record; the height on the object's centre (one potential every row, one-sided
# before C, re-anchored at C) with the actor's lift command the object's target height (one column); no table-return
# cost; the hand column's term weights 1 / 2 (max over the pads) / 0.5 / 0.3 / 0.3, joint 0.1; the object press cost
# capped at 3 / s; the critic's ladder_context and lift_context; continuation codec / pool v19. Fresh training only.
# 104 (11-26, exp/fr3-pland-20261126 on 103; the user 11-26): no row's hold, latch or window judges the hand side's
# (hand, arm, bracket) table contact any more - the ladder's intervals, the success hold (C0), the fixed final hold, P,
# the carry, the lift windows, the load record's carried share and the hold column's G_A (now the object press only);
# the hand-table soft cost and overload ending and the object press cost unchanged; the ladder's attempt, payment-size,
# margin and coupling logs count the training lanes, the coupling log reads the bound row's ledger after the switch, the
# preparation log has no hand-table column. Fresh training only.
# 105 (11-26, exp/fr3-pland-int-20261126: stage 2's 102 (rank localization, 0fa5e5500) with PLAN_D's 103 / 104 merged):
# the rank-local sampler, pool (section v20: v19 rank-local + PLAN_D's rows and identity) and checkpoint shards carry
# PLAN_D's ladder (K 15 / 24); the reference-depth table built at start-up on every rank. Fresh training only.
# 105 (11-26, exp/fr3-tablenear-s2-20261126, the number agreed for the merged line): 102's rank-local change, the v6
# FR3 starts (exp/fr3-tablenear-20261126: the v6 arm start table's composite near starts and hover cells) and the ladder
# sampler keyed by the parent grasp (its state per grasp, sampler state v2; rank shard v3 with the grasp ids; the reset
# draws the grasp by its probability, the placement uniformly). PLAN_D's 103 / 104 content joins at 105 in the merged
# line; this intermediate is never launched. Fresh training only.
# 106 (11-26, scratch/pland-int-on-tablenear-s2: exp/fr3-tablenear-s2-20261126's 105 with exp/fr3-pland-int-20261126's
# 105 merged): the v6 arm starts, their reset and the grasp-keyed sampler with PLAN_D's ladder (K 15 / 24, the
# reference-reachable row at index 1), rows, lift and pool (section v20). Fresh training only.
# 107 (11-26, exp/fr3-pland-rope-int-20261126 on 106; the user 11-26 "go straight to rope"): the hand column's
# position part and the palm excess from the learned rope value of the five finger chains with the beads' depth charge
# (hand_rope.py, object_sdf.py: 1 p(mean D) + 2 p(max D) + 0.5 p(Xc), max(e_pos, Xc), C_f = RMS (|x - x_ref| + depth))
# instead of the lone-ball node ways (1 p(mean W) + 2 p(max-pad W) + 0.5 p(Xh), max(e_pos, Xh)); the gates, the
# reference depth and the critic's finger columns keep the way tables; the stage contract records the rope value file
# and the signed-distance file by content. Fresh training only.
# 108 (11-27, exp/fr3-pertarget-grasp-20261127 on 107; the user 11-27): the start-type rule 甲 - per reset the grasp by its
# probability, then a fair near / hover coin per grasp (core/mdp/reset.py); a 乙 checkpoint does not resume.
# 109 (11-27, exp/fr3-pland-bsf-20261127 on 108; the user 11-27): every potential-paid shaping term of AdjustOnTable
# replaced by linear best-so-far progress on raw quantities (stages/adjustontable/best_progress.py: one episode best per
# quantity, no refund, claw-back or terminal settlement, the contact-memory coupling on the payments); the palm position
# the straight error (no Xc); the critic's best_progress_gap group; the contact stage context without the follower.
# Fresh training only.
# 110 (11-27, exp/fr3-pland-bsf-clamp-20261127 on 109; the table clamp of exp/fr3-table-clamp-20261127): the FR3
# controller bounds its push into the table at a watched body in table contact to 20 N (core/control/arm_actions.py,
# manipulation/controllers/fr3_joint_delta.py), the clamped excess pays 0.075 / (N s) (table_clamp_cost), the realized
# hand/arm-table soft cost is off and the total table force's EMA (alpha 0.1) at or above 100 N is the hand/table
# ending in place of the per-body 25 N / 45 N rules; the arm actuation and table-rule contracts record them. With it
# (the user 11-27) the lift phase: no lift-off row P (C at row 11); B3's airborne lift rows 11, 11.2, 11.4, 11.6, 11.8
# (palm band final + (1 - alpha) (loose - final), alpha 0 ... 0.8; height tolerance 5.0 ... 1.8 cm; the object and the
# hand off the table; each its own 0.2 s window, strictly sequential; 15 each once) before row 12 (1 cm, the final
# band; 100 spread over its 12 hold steps best-so-far); K 18 (B, B0) / 27 (A); the height and table-unloading
# best-so-far terms open at row 11 after C. Fresh training only.
# 111 (11-27, on 110): the approach cone of the reference-reachable row (stages/adjustontable/reference_depth.py):
# the row passes only with the reference hand's approach direction (FR3 link8 +z by the reference palm pose, turned by
# the object's live rotation) at most 100 deg from straight down on every tick of its window (the reach error: D inside
# the cone, +inf outside; the start's rows keep D alone), and the best-so-far quantity approach_excess =
# max(0, angle - 100 deg) pays 5 / rad (its own term approach_progress); D and the excess guide every row before the
# first lift row (the requirement stays the reference-reachable row's). B3's recall replaces the reference pad way:
# the plain Q0 at row 0, the direction-aware Q on the other recall rows, l = 1 cm, 2 per unit each (term
# reference_recall_progress; one masked row-distance launch). The arm B0-wristmax (the palm position quantity
# max(e_pos, Xc)). 16 best-so-far quantities, the critic's best_progress_gap 48 columns. Fresh training only.
# 112 (11-27, exp/fr3-pland-bsf-clamp-20261127 on 111; the user 11-27, C0: the common base of the ref-gate arms,
# logs/analysis/seated_depth_20261127/REF_ROW_RULES_v2.md section 8.0): the reference-reachable row judges the seated
# depth D_s = max(0, gap - h) <= 0 on every tick of its hold (the object set down as it is; at a native start the
# reset pose's, the catalog hull) - no approach cone, no deferred start pass, no zero-width margin toward it; the live
# reference depth quantity (60 / m, paid for height: a lift lowers D) replaced by the best-so-far seated depth (40 / m,
# term seated_depth_progress); it and the approach excess (now 10 / rad, only while the seated depth's best is above
# 0) pay only with the object on the table (clearance <= 1 cm, stages/adjustontable/table_support.py) and are frozen off it
# (B and the payment stay: an in-air improvement is paid at the touchdown against the pre-lift best), in the layout's
# guidance window (row 0 through guidance_window_end_row "ref", judged at the step-start row). The critic: the seated
# ledger in the old depth slots, a frozen quantity's current value in its gap slot, ladder_context's reference_reach on
# D_s and + min(clearance, 2 cm) / 2 cm (ladder_context 10 columns). The lift phase's drop rule (a) arms only after the
# object has been off the table. Fresh training only.
# 113 (11-27, exp/fr3-pland-bsf-clamp-C1a-20261127 on 112 + the B0 arm: C1a, the EARLY reference row,
# REF_ROW_RULES_v2 8.1): layout B's "ref" also qualifies an interval on row "8"'s palm and pad gates with reference S2 at
# every tick (LadderLayout.reach_fine_row; one witness per interval); the native start's prefix passes ref with any met
# geometric row (D_s no longer gates the geometric top); the critic's target-row progress at ref reads row 8's band.
# Fresh training only.
# 114 (11-28, on 113): the lift phase's drop rule (a) - the object back on the table above half its weight for 50 ms
# after a lift - removed (the user 11-28, logs/analysis/drop_oob_20261128: 48 / 72 of its drops were objects still
# held, put back after a 1 - 2 cm lift); (b) slip > 3 cm and (c) no validated reference finger for 50 ms stay. Fresh
# training only.
# 115 (11-28, exp/fr3-pland-bsf-arm4-20261128 on 114; arm 4 = C1a + arm 3's per-finger exposure, REF_ROW_RULES_v2.md
# 8.1 + 8.3): the four mean / largest finger ledgers (chains, pad angles) replaced by two families of five per-finger
# start-relative progresses P_f = w_f (D_f,0 - D_f) and a worst-finger record max_f D_f,0 - max_f (D_f,0 - P_f) (chains
# 3 / m each and 30 / m; pads 0.24 / rad each and 1.2 / rad), w_f = 0.1 + 0.9 x_f x_p the reference hand's seated
# exposure per finger and of the palm / bracket / link7 (stages/adjustontable/seated_exposure.py, once per control step
# in the best-so-far launch); 24 best-so-far quantities; the critic's best_progress_gap 48 -> 68 columns (per quantity
# gap and B, the 12 scalar quantities' set bits, one set bit per family, x_f x5 and x_p). The ref row, its witnesses
# and the layout are C1a's. Fresh training only.
# 116 (11-28, exp/fr3-lift-v2-20261128 on 115; the user's final lift rules, logs/analysis/flip_review_20261128/
# LIFT_SUPPORT.md section 0): the exact target T = z_obj(C) + dH stored once at the first C from the object centre's
# true height (kept through retries); the actor's lift command (T - its measured object height) / 30 cm clamped to
# [-1, 2] (the critic's true copy the simulated height); dH ~ U(10, 30 cm); the lift rows' height tolerances 5.0 /
# 4.3 / 3.6 / 2.9 / 2.2 cm and row 12's 1.5 cm; table support in every lift row (no object-off-table condition); no drop
# ending (the slip / no-contact rules and their -5 removed): a put-back (after C the object on the table with no hand
# body above 0.1 N for 50 ms) returns the episode to row 11 and C is re-earned, T, the height record and the paid rows
# kept, a redone row unpaid (the ladder's h_max, put-back count; counting policy v5); the height best-so-far (40 / m,
# HEIGHT_PROGRESS_RATE) updated only while held, open once T is stored; the table-unloading term and the after-C load
# record removed (the pool codec v22 without H); the finger mask by row (rows 0 / ref: the reference fingers - their
# per-finger ledgers, worst records and joint errors -, from row 1 every finger; a closed gate's semantics at the
# switch; the ref row's fine witness on the reference fingers' pads, the interval 7 columns): 27 best-so-far
# quantities, best_progress_gap 82 columns (+ the reference-finger bits), lift_context 10 (put-back run, slip),
# ladder_context 11 (h_max / K). Fresh training only.
# 119 (11-29, exp/fr3-lift-v2-ropev3-20261129 on lift v2's 116; rope v3 of exp/rope-v3-20261129 merged, the user 11-29):
# the finger chains' rope value v3 (hand_rope.py, rope_chain_value/v3 rope_chain_value_v3.npz) - each chain the
# finger's root joint, its nodes and the rigid fingertip (thumb 4 points, padded), D_f = the SUM over the chain's
# points of s_k + depth_k + kappa e_k (e_k the learned per-node excess; hand_rope_normalisation "sum" by default,
# kappa 1, node excess weight 0), the stage contract's rope record with the composition. Fresh training only.
# 122 (11-29, exp/fr3-lift-v2-ropev3-20261129 on 119, experiment 1; the user's 11-29 decisions): row 0 judges the
# contact condition - some hand body (palm or finger link) pressing the object at the possession threshold AND the
# wrong-side check W (every reference finger's learned v3 excess E_f = sum_k e_k <= G_WRONG_SIDE, 30 mm) - at every
# tick; ref the reachable condition - D_s <= 0 or its fine witness (the palm 3.5 cm / 30 deg, the worst reference-finger
# pad 2 cm of way and 45 deg, the hand loaded, on or off the table) - AND W; the finger rows 1-9 the hand's load in
# place of reference S2 (the final hold, the lift rows, 12 and the success keep S2; counting policy v6); the interval 8
# columns (+ W's); the critic's progress at ref against the witness; the best-so-far reference hold duration q = min(tau,
# 1 s) / 1 s of the run of intervals qualifying ref, from row 0's confirmation until the first lift row, on the table
# (rate 4): 28 quantities, best_progress_gap 85 columns; the reachability memory (set by the reachable condition held
# 0.2 s, a loss of 1 s expires it, then D_s pays two-way at 40 / m until it is set again; reward reach_memory_depth),
# ladder_context 15 columns (+ its set / expired bits, loss fraction, charged depth); the chain finger rates / 5 for the
# summed D_f (0.6 / m per finger, 6 / m for the worst records); the pool codec v23 stores the run, its best and the
# memory. Fresh training only.
# 127 (11-29, experiment 1 on 122; the user's 11-29 rule B, 125 / 126 taken by the old lift v2 / arm A tips): row 0's
# contact condition is the hand loaded AND (W OR D_s > 0 at some tick of the interval) - below the table pushing /
# prying contacts are necessarily off the reference's sides, a reference held only in the air never needs W for
# contact (ladder.contact_side_clear; counting policy v7); the reachable condition unchanged ((D_s <= 0 or the fine
# witness) AND W). Fresh training only.
# 130 (11-29, exp/fr3-layoutR-ropev3-20261129 on 127; layout R, the user's 11-29 decisions;
# logs/analysis/tipfix_design_20261129/DESIGN.md, the spec overriding it): the ladder 0 (the hand loaded 0.2 s), 1 .. 8
# (the palm bands, loaded), 8.1 (band 8's palm, D_s <= 0, held 1 s), 8.2 .. 9.8 (palm and pads, loaded, coupled), 10.0
# (S2), the lift rows, 12; table rows 7.5, the final hold 50, the lift rows 15, 12 100; every hold and window on the
# object's support (resting on the table top inside its footprint or carried; no guidance pays without it); no W, no
# fine witness, no reachability memory; a native start passes 8.1 with D_s <= 0 at rest; the best-so-far phase rates
# (before 8.1: palm 18.75 / m 2 / rad, the object-directed reach 37.5 / 3 + 15 per m - arm R-noobj without -, contact
# hold 4, D_s 80 / m, approach 20 / rad, reference hold 8; from 8.2: palm 37.5 / 4, chains 2.4 / 24 per m, pads 0.48 /
# 2.4 per rad, joints 0.1, the direction-aware recall 4), no exposure weight, every record reset to its best of the
# hold window at a new episode high; the lift height a per-step level 0.015 / (1 + |z - T| / 5 cm) in place of its
# best-so-far; no plain recall, no finger mask, no reference-finger records: 29 quantities, best_progress_gap 83
# columns (the reference-finger bits gone); ladder_context 12 columns (+ the support bit, the
# memory's four gone); the pool codec v24. Fresh training only.
# 131 (11-29, exp/fr3-layoutR-ropev3-20261129 on 130; Codex's review of 7e296ca9 and the user's decisions): every
# confirmed row pays its flat units (no margin factor; counting policy v8); the reference hold runs on row 8.1's own
# per-interval predicate (resting or carried, not frozen off the table) and a record reset settles the step's own
# payment first; the start-rule quantities pay at the step-start row's rate; K keeps its best through a support loss;
# the record reset rebases frozen quantities from their on-table samples; the lift level pays above the C height
# (0.015 max(0, f - b) / (1 - b)); each fingertip's object reach 15 / m (was 3); a NaN or zero quaternion gives a NaN
# object distance; the support's |F_z| read in the fused tick launch. Fresh training only.
# 132 (11-29, on 131; the loophole review's #1 and the user's decision): a per-quantity ``resets`` flag - the contact
# hold, the reference hold and the six fingertip reach quantities keep their records across a new-high reset (at most
# once per episode), every other quantity rebases as before; the LadderReset/ slack log. Fresh training only.
# 133 (11-29, on 132; the user's decision): palm_object_distance keeps its record across a new-high reset too - all
# seven object-reach quantities (no row gates on them; the rows gate on palm -> reference). Fresh training only.
# 134 (11-29, on 133; the user's decision): three guidance phases by the gate's row - P0 row 0, P1 rows 1 .. 8.1, P2
# from 8.2 - in one rate table per arm (best_progress.Quantity.rates): P0 arm R the object reach (37.5 / 15 + 15 per m)
# and no palm position, arm R-noobj the palm toward the reference 37.5 / m and no reach; the palm's rotation 4 / rad
# in every phase, its position 37.5 / m in P1 and P2 (until now 18.75 / 2 before 8.1); the rest as before. Fresh
# training only.
# 135 (11-29, on 134; the user's 11-28 decision, dropped by the layout R spec since 7e296ca9): the seated depth 80 / m
# and the approach excess 20 / rad pay in P2 too, through their guidance window (rows 0 .. 10.0). Fresh training only.
# 136 (11-29, on 135; the user's decisions): the contact hold a two-way level (B3-style: 4 (Phi - L) per step, L <- Phi;
# rows 0 .. 10.0, deferred while unsupported, closed on the lift rows, installs L = Phi unpaid) in place of its
# once-per-episode best-so-far; the shadow-ledger monitor (LadderReset/<term>/repaid, log only). Fresh training only.
# 137 (11-30, on 136; the user's decisions): the object pose estimator's rotation jitter SimToolReal's form on our 30 Hz
# frames - an angle uniform in [-5 / sqrt(2), +5 / sqrt(2)] deg about an isotropic unit axis (the sensor contract's
# object_jitter_rotation_max_rad, in place of the per-axis Gaussian 3.5 deg) -, and the object-pose delay U{0..36}
# ticks (0-150 ms; until now U{7..36}). Fresh training only.
# 138 (11-30, on 137; the user's decisions): AdjustOnTable trains without the tracking loss (the 30 Hz frames, their
# 2.5 % dropout and the episode's bias kept); the object pose delay per exposure - the episode's base U{0..36} ticks
# plus U1 - U2 (U1, U2 uniform on {0..4} ticks) where the sum stays in 0..36, else the base -, the actor holding the
# delivered frame with the newest exposure stamp (the sensor contract's object_pose_delay_jitter_ticks); an exposure on
# the reset's tick is the reset's reading itself (one pose realization). The pool rows carry the frames in flight in
# place of the per-tick held-frame ring and the reset's reading (continuation codec v25). Fresh training only.
# 139 (11-30, on 138; the user's decisions): the shaping arm "B" (env.actions.task_state.shaping_arm; best_progress.ARMS)
# - arm R's guidance without layout R's support rule and with the failure claw-back (rewards.FallClawback, the last
# reward term: a failure ending takes back max(S, 0) of the reward the episode earned since its start or restore and
# charges the arm's extra price); the critic's ladder context gains the claw-back-at-risk column (0 in arms R / R-noobj,
# whose rewards are unchanged). Fresh training only.
# 140 (11-30, on 139; the user's decision, agreed with Codex: logs/analysis/workspace_region_20261130): the table region
# level - 0.015 / (1 + (x / 0.195)^6 + (y / 0.29)^6) per control step of the object's root relative to the environment
# origin, in the guidance window (rows 0 .. 10.0, the step-start row) while supported - in arms R and R-noobj (arm B
# without it), its own reward term table_region_level. Fresh training only.
# 141 (11-30, on 140; the user's decisions, the lift agreed with Codex: logs/analysis/lift_level_20261130): row 8.1's
# hold 0.2 s (one success hold; 1 s until then) and the reference hold duration saturating at it (2 for 0.2 s); the
# reachability duration (best-so-far 4 x min(tau_D, 1 s) / 1 s of D_s <= 0 with the object supported, on the table,
# until 8.1 is confirmed; its run and best continuation-pool columns, codec v26); the lift height level linear in the
# rise from C, 0.05 max(0, 1 - |z - T| / dH) per control step through rows 11 .. 12 (until then 0.015 (f - b) / (1 - b)),
# the success time bonus (the success step's level x (1 - gamma^n) / (1 - gamma), n the steps left) and the first C's
# certificate 7.5 once - three reward terms. Fresh training only.
# 142 (11-30, on 141; the user's decision, logs/analysis/reachability_20261130): the reachability condition
# (ladder.reachable_interval: row 8.1 with palm band 8, the two duration runs) judges the LIVE reference depth D = max(0,
# -h) - the reference hand at the object's current pose not below the table top - instead of the seated D_s (an object
# held up by the hand at the reference read as unreachable); no approach cone; the start scan credits 8.1 by the same
# condition at the start pose, a near start counting as supported; the critic's ladder_context reach
# column reads D; the reachability duration's window the whole table phase (the guidance window; until then closed at
# the 8.1 confirmation); the seated-depth and approach guidance unchanged. Fresh training only.
# 143 (11-30, on 142; the user's decision): the reachability condition's margin REFERENCE_REACH_MARGIN_M 5 mm (D <= 5 mm;
# 0 in 142) - the reference's own few-mm finger-link penetration at the object's bottom edge no longer blocks 8.1 (exp2:
# 15 % -> 2.4 % of the completed final grasps rejected); the contract records it, COUNTING_POLICY v11. Fresh training only.
# 144 (11-30, on 143; the user's decision, logs/analysis/two_ladder_20261130): layout T, the two ladders - A0 (contact),
# the depth rows A1 .. A9 and the switch A10 on the effective reference depth D* (the live depth where the palm holds at
# the reference, else max(D, D_s - 1 mm)) or the final grasp, then B0 (contact; skipped after ladder A), B1 .. B9 (palm
# and pads at band j, the hand loaded, the reachability certificate) and the final hold B10, the lift rows and 12 (28
# rows); the switch's start window, A0's start contact unpaid, the anchors at A0 and the switch; arm T (arm B's
# claw-back, ladder A's guidance to the object, ladder B's to the reference installed at the switch, the seated depth
# never reset); the critic's ladder_context with the depth progress, the D* closeness and the switch flag; interval
# column 4 D*; COUNTING_POLICY v12. Fresh training only.
# 145 (11-30, exp/fr3-twoladder-20261130 on 144): the region-guidance arm's rules (the support rule, the table region
# level, no claw-back), A0's pad guidance and the pads' pool records, Codex round 5's fixes (codec v28), the height
# best-so-far normalised by dH (15 per full lift; d4a30f14e of exp/fr3-liftbsf-20261130; not B3's table-return cost),
# and the hold-break claw-back (the user 11-30): the two duration quantities two-way levels on their clocks (the
# reachability clock paused off the table, cleared without the certificate), the height paid above its C origin and
# cleared at a 2.5 cm regress or a put-back; codec v29. Fresh training only.
# 146 (11-30, on 145; the user: "两阶梯过了参考可达的门槛后不要再在每个晋级挡设置参考可达的门槛了，反正有引导", "要是我直接满足B6了你去
# B0干嘛呢 / B0是給没有做过A0的", "近处起点也有锚不到的你懂吧 ... 那就给他锚定到A对应挡位"): B1 .. B9 without the reachability
# certificate; the native start scanned at its start pose (reachable: the highest B row met or the switch; otherwise
# the highest depth row met or A0; unpaid), the switch's start window and its h = 0 payment removed (COUNTING_POLICY
# v14); the critic's best-progress columns gain the claw-back's state (the reachability level's origin, the height's
# origin and armed bit; f1b9b3e87 of exp/fr3-liftbsf-20261130). Fresh training only.
# 147 (11-30, on 146; as d070e7bcd of exp/fr3-liftbsf-20261130 where the lines share a rule): the height's funded
# level (Codex round 2 on f1b9b3e87: a clear returns only the paid part of its level above the value; an unpaid
# advance of B is never charged), a critic column; no support rule in the lift phase (the user 11-30: "两组都去掉以后统统
# 去掉！" - the lift rows' and 12's windows, the ledger's gates on lift rows); the reachability clock earns only on
# intervals resting on the table at every tick (the support rule's resting branch, clearance <= 1 cm); B0 counted in
# parallel with B1 .. B10 and implied, unpaid, by any of them confirmed (the user 11-30: "要是我直接满足B6了你去B0干嘛呢").
# Fresh training only.
# 148 (11-30, on 147; as bb91ec194 of exp/fr3-liftbsf-geosupport-20261130 where the lines share a rule, the user's
# 11-30 decisions): the table phase's support purely geometric on the object's centre (over the footprint minus the
# 1 cm edge band, not more than 5 mm below the top; no force test: the rows, the guidance gates, the region level, the
# start scan's support at t = 0); the reachability clock earns where supported with the clearance <= 1 cm at every
# tick; the lift phase without a support rule but the drop test (no lift row confirms, no lift-row gate pays or clears
# from the step the centre went more than 5 mm below the top) and its guidance but the height only while held; the
# lift target T = the robot base's height + H, H ~ U(20, 35 cm) drawn at every native start, the height record
# normalised by T - z(C) (pool codec v30 without the object's start height); no height clear on a failure step; Codex
# round 7 on 793536099: the duration levels settle a break at its boundary (never closed by the support), start at 0
# and every selected restore installs them from its clocks, a non-finite height is no value and an install never
# caps it. Fresh training only.
# 149 (11-30, on 148; the user: "一旦触发就锁住到回合结束，那直接锁住结束掉回合不就行了"; Codex round 4 on the sibling line):
# the object's centre more than 5 mm below the table top at any tick ends the episode as the out-of-bounds failure
# (its fall rule, -2 cm at the control step until then), the failure step paying nothing - the contact records no
# increment either; the lift phase's per-step drop gate removed; step_supported starts from the start pose; the lift
# target's H ~ U(25, 35 cm) (T above the highest valid near start). Fresh training only.
# 150 (11-30, on 149; the user: "什么鬼开局不是悬空吗"): a non-reachable native start begins at A0 (its depth rows anchored
# at A0's confirmation, unpaid), not at the highest depth row its D* meets. Fresh training only.
# 151 (12-01, exp/fr3-implicit-pd-20261201 on 150; the user 12-01): the FR3 arm a plain joint PD through PhysX's implicit
# joint drive (SimToolReal's arm) at the 12-01 calibrated K / D, the drive force within the effort limits, the
# controller's ramp as its position / velocity targets and the gravity compensation as the joint effort - no force band,
# torque budget, torque-rate limit or table clamp (the gain draw writes the drive; pool codec v31 without the commanded
# torque); the PC side's windup bound b = the windup torque / nominal K. The table force cost in place of the clamp's:
# per physics tick the measured table force's excess above 20 N at the most-pressing hand or arm / bracket body, the
# control step's mean, 0.075 / (N s) (rewards.table_force_excess_cost); the 100 N EMA backstop unchanged. Fresh training
# only.
# 152 (12-02, feat/reach-redesign-20261202 on main c71c5c6c9; the user 12-02: reference reachability redesigned from
# scratch, step one): layout T without the depth rows A1 .. A9 and the switch A10 (K = 18: A0, B0, B1 .. B9, B10, the
# lift rows and 12); A0's confirmation passes B0 and anchors the B rows its interval meets, unpaid, and installs ladder
# B's guidance unpaid; the native start scan: reachable (D* <= 5 mm, valid, supported) the highest B row its palm and pad
# bands meet, else A0 passed, otherwise A0; every reachability guidance removed (the seated depth, the approach excess,
# the reachability duration and the switch hold, their clocks, critic columns and pool column; codec v32); the critic's
# ladder_context without the depth progress; interval column 4 (D*) removed; COUNTING_POLICY v15. Fresh training only.
# 153 (12-02, the same branch; the user 12-02): the FR3 start table v7 (approach <= 90 deg; near / hover by mode); no
# lift permission C0 / C / P, no certificate term, no direction condition and no same-side rule R - B10's confirmation
# starts the lift (the rise T - z_obj there, the height record unpaid there), the lift windows judge no contact, a
# put-back returns to row 11 with nothing to re-earn; the critic's lift_context 10 -> 8 columns; the lift rows' palm
# rotation 30 deg loose and airborne pad bands (3 cm / 50 deg loose); the record reset's worse rebase charged at the
# entered row's rate; the approach excess back as a two-way level beyond 90 deg (its best-progress critic columns);
# codec v33. Fresh training only.
# 154 (12-03, the same branch; the user 12-03): the reference hand's live depth back as a two-way best-progress level
# at 80 / m (its own term depth_progress, open off the table; its best-progress critic columns); the original FR3 start
# table again (main's, no 90 deg approach rule; 153's v7 table reverted), the approach excess's 90 deg cone its own
# constant. Fresh training only.
# 155 (12-03, the same branch; the user 12-03): the finger quantities (finger_progress) settle as two-way levels,
# uncoupled, at the B9 -> B10 frontier (step-start row the final hold), best-so-far records elsewhere; the palm unchanged.
# Fresh training only.
# 156 (12-07, feat/next-run-ladderA-20261207; the user 12-07): layout T's ladder A back (A0, the depth rows A1 .. A9,
# the switch A10; K = 28), the finger guidance installed at the switch; the ladder context's depth progress column back;
# the approach-excess cone 100 deg; every paid row's payment spread over its hold steps (the ladder milestone reward).
# Fresh training only.
# 157 (12-07, feat/next-run-depthbsf-20261207; the user 12-07): the live depth and the approach excess take T5's seated
# depth / approach semantics - best-so-far records frozen off the table (the depth never reset, the approach rebased at
# new highs and open only while the depth's record is above 0) - instead of two-way levels. Fresh training only.
# 158 (12-08, feat/actor-drop-age-progress-20261208 on 157; the user 12-08: "这个不是给到critic吗，我从来没有同意给actor"):
# the delivered object pose's age leaves every actor's policy group (FR3 194 columns, floating hand 175; an actor input
# since 38 on Claude's proposal, never approved by the user); the critic reads it once, as the sensing context's column
# object_pose_age_s (38 columns, before the hold mask). Fresh training only.
# 159 (12-08, the same branch on 158; the user 12-08): the goal progress (2 columns) leaves every actor's policy
# group (FR3 192 columns, floating hand 173): a fixed rescale of the goal error magnitude since 10-28. The critic reads
# it once, of the simulated state, as its own group goal_progress (AdjustOnTable and Grasp; running-normalized as a
# plain column); the policy normalizer has no goal progress segment or count (goal_progress_count). Fresh training
# only.
# 160 (12-08, the same branch on 159; the user 12-08): the D2 split head's network reads the detached actor latent and,
# per hand joint, only the split state's p and f (2 x 22 = 44 columns, the hand_split group's leading feature blocks;
# 110 until now). f_max is a per-joint constant, and p_lo / p_hi are the measured joint against its fixed command
# bounds, already in the actor's proprioception. The hand_split group keeps its 110 columns: the analytic ownership
# split still reads all five features. The D2 contract records the head input layout. Fresh training only.
# 161 (exp/pair-20261209, the actorin B10-lag pair): the training contract records the parameters a fresh run started
# from (training.initialization: agent.init_donor and its load, core/rl/init_donor.py); not a resume condition.
# 162 (exp/lstm-ln-20261209, 12-09): the recurrent heads read LayerNorm(h_t) with an elementwise affine
# (recurrent_output_layer_norm, model.recurrent.output_norm and the head layout's encoder record it; rl_games' recurrent
# layer_norm); the carried LSTM memory is unchanged. A donor without the norm leaves it at weight 1, bias 0. Fresh
# training only.
# 163 (exp/lstm-wd-20261210, 12-10): agent.actor_lstm_weight_decay / critic_lstm_weight_decay - decoupled (AdamW) decay
# of a role's LSTM matrices in its own optimizer group actor_lstm / critic_lstm (appended when > 0);
# training.recurrent_ppo records lstm_weight_decay and the optimizer groups. Fresh training only.
# 165 (exp/rlg-ln-wd-20261210, 12-10; 164 is the weight decay without the LayerNorm): agent.algorithm.kl_schedule -
# "epoch_mean" moves the actor's rate once per epoch on the ranks' mean epoch KL (rl_games' AdaptiveScheduler,
# SimToolReal: threshold, start rate, bounds as fields); training.recurrent_ppo.kl_schedule records it ("minibatch":
# rsl_rl's rule, unchanged); agent.algorithm.bounds_loss_coef / bounds_loss_soft_bound - rl_games' bound loss on the
# hand's mean latents, recorded as training.recurrent_ppo.bounds_loss. Fresh training only.
# 165 also (exp/rootcause-advscale-20261210, 12-10; the 12-09 switch c52465295 on this line): agent.advantage_scale.enabled.
# No bump: with the scale on, the checkpoint and its contract are unchanged; without it the contract's
# training.advantage_scale is kind "none" and the state has no advantage_scale section, so either kind of run refuses
# the other's checkpoint on the contract.
# 166 (exp/clip-bounds-20261211, 12-11): the one-dimensional action map is a clip to [-1, 1] (the hand's 44 commands /
# 22 D2 net drives and the FR3 arm's 7 requests; the sqrt map g before): PPO scores the unclipped latent with the plain
# Gaussian density and entropy (distribution ids clipped_scalar_gaussian / d2_net_clipped_scalar_gaussian); the bounds
# loss covers the arm and the hand (global term beyond 1.1, plus the state term on the chain's discards, the
# command_chain observation group; agent.algorithm.bounds_loss_state_coef / _state_allowance); the hand over-limit cost
# no longer charges its range and feed-forward range parts (metered only). A checkpoint of the sqrt map is not resumable.
# 167 (exp/clip-bounds-20261211, the user 12-11): no force unloading - AdjustOnTable's hand and arm terms are the plain
# SharpaMITAction / FR3JointDeltaAction (the fingers' feed-forward unloading above 25 N object / 20 N table force and the
# arm's table retreat above 20 N removed, with their Metrics/ff_unload/* logs and the hand_unloading resume amendment);
# the hand's feed-forward discard is the plain clip's; the command_chain group loses its unloading-finger and pressing
# columns (88). The soft cost, the table force cost and every backstop / safety ending are unchanged.
# 168 (exp/clip-bounds-20261211, the user 12-11): the exploration std starts at 0.6 on the arm and on the hand's net
# drives in every block (an init donor's std table is not taken; shared.exploration.initial_std, training.initialization
# configured entries) and is capped at 1 (log std <= 0 by an in-place projection after every optimizer step;
# shared.exploration.log_std_bounds); SAPG's entropy ladder is one per channel (sapg.entropy_ladder_arm 7e-4 / 5.4e-4 /
# 3.7e-4 / 2.6e-4, entropy_ladder_hand 4e-4 / 3.4e-4 / 2.5e-4 / 1.8e-4 by default, launch-overridable; per row the sum
# over action groups of the block's channel coefficient times the group's entropy); the balanced failure surcharge starts
# above delta 0.49/s in AdjustOnTable (the term's param delta, recorded; Contact keeps the 60 Hz break-even 0.6012/s).
# 169 (exp/lift-cumulative-hold-20261211, the user 12-11): the lift rows 11 ... 11.8 and 12 count their qualifying
# control intervals over the episode (every physics tick qualifying; a break keeps the count; 12 pass the row, each
# paying its total / 12; counting policy v17), the palm's steadiness replaced by the object root's (a 49-tick ring within
# 1 cm of its oldest, full and finite), the put-back (back to row 11) and its claw-back trigger removed (its detector
# releases the slip's reference only); the critic's lift_context keeps 9 columns (the two row counts in place of the
# window runs, the object drift in place of the put-back run) and ladder_context's count column reads the current lift
# row's count on the lift rows. Fresh training only.
# 170 (the same branch, the user 12-11 evening): the object root's steadiness anchored at the first tick of the current
# run of ticks meeting the rest of the qualification (at most its last 48 and the current), the old windows' anchor, in
# place of a trailing full 49-tick ring - a run's first interval counts. Fresh training only.
# 171 (the same branch, the user 12-11 night): no steadiness condition at the lift rows 11 ... 12 (the object ring, its
# drift and the critic's drift column removed): within the tolerances is the hold. Fresh training only.
# 172 (exp/split-r9-20261212, the split redesign's verification arms, 12-12): the D2 net drive is one increment of the
# static drive per unit whatever the load estimate reads; the book-keeping is rule B (core/rl/split_head.py: the load
# band, retire first, hand-over under load, no drain at a low estimate; the unexecutable drive on the joint-target
# request); the split state carries the command filter's states and the joint reading (8 x 22); optional force heads on
# the net drives' mean (agent.actor.force_heads). Fresh training only.
# 173 (exp/ruleb-g99-20261215, user 12-15): PPO gamma and the task state's discount 0.99 (core/constants.py DISCOUNT;
# was 0.998): every discounted ledger (the balanced and absorbing failure tails, the reference-contact credit) follows.
# Fresh training only.
# 174 (exp/hifi-hand-20261216, user 12-16): the hand's colliders are Sharpa's 56 high-fidelity convex hulls (metal 0.1,
# gray skin 0.6, fingertip pad 0.8 static = dynamic; the pads compliant) with the 5 mm torsional patch on the hand's
# colliders only (not the FR3 arm or bracket); the friction randomization writes through the compliant material setter
# and keeps the pads' stiffness and damping (friction contract "writer"); the robot contract describes the hand's
# colliders and contact materials ("hand_contact"). Fresh training only.
# 175 (exp/hifi-hand-20261216, user 12-16): PPO gamma and the task state's discount 0.998 again (core/constants.py
# DISCOUNT; 0.99 since 173): the balanced and absorbing failure tails, the reference-contact credit, AdjustOnTable's
# surcharge threshold (0.4902/s) and Contact's break-even follow. Fresh training only.
# 176 (exp/next-20261218, user 12-18): each distal phalanx's shell hull is split into the rigid piece under its pad (the
# pad's friction 0.8, drawn with the pads by the friction randomization) and the rest (gray skin 0.6); the robot
# contract's hand_contact and the friction contract's robot_bodies describe it. Fresh training only.
# 177 (exp/next-20261218, user 12-18): the distal shell's pad-friction piece is exactly the shell the pad covers (the
# pad hull above it along the shell's outward normal): the hull inside the prism over the covered surface's outline,
# the gray rest in convex pieces (147 hand colliders). Fresh training only.
# 178 (exp/next-20261218, user 12-18): every dataset object's static and dynamic friction is 0.5 (the dataset USDs
# author 0.6; core/scene/materials.OBJECT_FRICTION), the friction randomization scales it. Fresh training only.
# 179 (port-p2d, Newton port 12-18): physics DR on Newton. Friction factors are drawn continuous U(0.5, 2) per
# surface and written into the pair-friction kernel's class factors (no 64 levels, no material budget); mass / inertia,
# arm drive gains, hand PD gains and arm joint friction (MuJoCo frictionloss, N m) through the Newton model writers;
# static_com dropped. The friction, PD-gain and arm-friction contracts name the Newton writers. Fresh training only.
# 180 (port-p2d, user 12-18): the pad stiffness randomization: one factor per environment, log-uniform in [0.5, 2],
# on all five pads' contact stiffness (nominal 5800 N/m, damping fixed); the critic's physics context gains
# log_pad_stiffness_factor (6 columns) and the continuation-pool rows carry the factor. Fresh training only.
# 181 (port-p2d, user 12-18): the continuation pool records on every always-original training lane (no recording_envs
# subset of 2048) and stages one candidate per recording lane (no candidates_per_update); pool v21. Fresh training only.
# 182 (port-p2d, 12-18): the contact-physics contract records MuJoCo's noslip post-pass (iterations, tolerance); the
# FR3 arm starts are drawn and their IK seed selected in Warp kernels (ArmStartTable float columns float32). Fresh
# training only.
# 183 (exp/next-20261218 179, the user's group B 12-18): no command filter (schema 60 to here): the hand and FR3 arm
# action terms execute the bounded requests unchanged; the split state is (p, f, p_lo, p_hi, f_max, q), 6 x 22, without
# the filter states z_q / z_f; rule B on the w = 1 case; the command_chain group without the filter columns; the
# continuation codec v35 without the filter states; no command_filter contract entry; the hand / wrist mean high-pass a
# monitor (weights 0, scored on the executed requests). Fresh training only.
# 184 (exp/next-20261218 180, the user's speed x0.8 of 12-17): the hand's commanded joint speed 1.2 rad/s (position
# step 0.02 rad at 60 Hz, the feed-forward step Kp s x0.8), the FR3 arm's 0.64 / 0.96 rad/s and 4 rad/s^2; the hand's
# held-state cost unit s0 stays 0.075 rad (a fixed constant, no longer velocity limit x 0.05 s); the feed-forward
# scales contract records the position step. Fresh training only.
# 185 (exp/next-20261218 181, user 12-18): the arm start table v7 - per (orientation, level) a held-up near start's
# initial hand feed-forward scale, per target its reference squeeze torque; the FR3 reset holds scale x torque, clamped
# per joint to the feed-forward bound, from a written held-up near start's reset (zero for every other start). Fresh
# training only; the v6 tables are regenerated (feed-forward columns float32, gathered on the device with the Warp start
# draw's rows, port-p2 182).
# 186 (Newton version, user 12-18): the SAPG entropy ladders raised and narrowed (blocks 0 / 1 lead, block
# 3 trails in every run): sapg.entropy_ladder_arm 8.5e-4 / 7e-4 / 5.9e-4 / 5e-4, entropy_ladder_hand 4.8e-4 / 4e-4 /
# 3.4e-4 / 2.9e-4 by default (core/rl/sapg.RECIPE, still launch-overridable). Fresh training only.
# 187 (Newton port, P2-D 12-18): the continuation codec v36 - the FR3 sensor model no longer carries the floating base's
# command FIFO (only a BaseDeltaPoseAction robot allocates it), so an FR3 pool state of codec v35 is refused by the
# layout check; a frame is captured and restored in one launch each (state_gather.py). Fresh pools only.
# 188 (Newton port, user 12-18): torsional friction on the pads only - a pad contact (the DP shell under the pad
# included) r_t = clamp(g_f (F / ke)^0.258, 1.32 mm, 4.65 mm), g = (0.0170, 0.0147, 0.0143, 0.0143, 0.0149); every
# other pair (skin, metal, arm, object-table) none (MuJoCo's floor) in place of mu x 5 mm on every classified pair; the
# friction contract records the pad rule and the per-pair radii. Fresh training only.
# 189 (Newton port, start choice v8, user 12-18): the arm start table v8 - per (orientation, level) and physics bin (3
# mass x 3 hand-object friction bins, core/mdp/start_bins.py) a held-up near start's feed-forward rung into the table's
# ladder, NO_RUNG where it is not drawn; every environment's bin from its own draws (not a donor's), computed at each
# start draw; a near draw takes only the pairs usable in it (rule 甲's near rows per bin); the start window's held-up
# counts per bin and SAPG block. Fresh training only; the v7 tables are regenerated.
# 190 (Newton port, user 12-18): the object-table pair's torsional radius 1 mm (PairFrictionCfg.torsion_pairs entries,
# was none); the pads keep their depth rule, every other pair none. Fresh training only.
# 191 (Newton port, user 12-18): no smoothness lanes and no hand command smoothness loss - every environment of a rank
# is a PPO training lane (no 256 reserved noise-free lanes, no fixed targets or rows, no lane filters in the sampler,
# course, pools, balanced failure or episode logs; the clone strategy v6 without the training-lane reservation); the
# hand / wrist high-pass is a monitor only (core/rl/command_highpass.py: every lane's executed requests over the
# rollout, one Warp kernel per update, its sums riding the update's one KL transfer); no hand_command_smoothness
# runner state section, actor replay or runner configuration. Fresh training only.
# 192 (Newton port, P2-H, user 12-18 "按照成功率切换物体练习"; 191 is the smoothness deletion): the object swap at
# reset - rule 甲 draws the grasp among all of the rank's grasps by the sampler's probabilities and the environment
# takes its object (the catalog's live index, the Newton body variant, its mass from the environment's own mass place,
# then its physics bin); the mass record is a per-episode draw (refreshed at every native reset), the place
# u ~ U[0, 1) stays the environment's. Fresh training only.
# 193 (Newton port, P2-H, user 12-18): the ladder sampler (version 3) draws by rule Q over the rank's grasps -
# x = (1 - s)^2 of the final reach, a centred linear map with a floor of 0.55 and a cap of 5 times the uniform share, no
# progress term, no mastered share, normalized over the rank - and keeps the easy cohort (the first 32 grasps of the
# rank to be mastered, kept for good: the forgetting watch). Fresh training only.
# 194 (Newton port, user 12-19): no command high-pass monitor (core/rl/command_highpass.py deleted; no
# Loss/hand_highpass_l1_* or wrist_* readouts; the D2 teacher keeps its own trajectory FIR in core/rl/split_teacher.py);
# the AdjustOnTable runner's default is the big-net recipe - 1024-1024-512-512 actor and critic heads, the epoch-mean KL
# schedule (threshold 0.016, rate cap 1e-2), the actor's LSTM square decay 0.04, the std at the actor's rate, no
# conditional advantage scale. Fresh training only.
# 195 (Newton port, user 12-19 / 20): the finger chains' per-node excess from the whole-hand rope field R21
# (stages/adjustontable/hand_rope.py: field.ts on the chains' 24 valid points, the episode target's grasp row from
# lookup.pt, a standard-normal noise per environment drawn at every reset and held over the episode, not stored by the
# pool) instead of the per-chain rope v3 query (rope_chain_value/v3, hand_rope_cuda.py deleted); the chain definition
# (roots, fingertips, radii) as constants; the composition unchanged. Fresh training only.
# 196 (Newton port, user 12-20): the rope field's noise eps = sigma x N(0, 1) with sigma the configuration's
# hand_rope_noise_std (1 by default; 0: eps = 0, the Newton step-0 run), recorded in the stage contract. Fresh training
# only.
# 197 (Newton port, user 12-20): the actor's and the critic's MLP head as a model configuration (core/rl/model/heads.py:
# "plain" rsl_rl's MLP - the default, unchanged -, "layernorm" Linear -> LayerNorm -> ELU per hidden layer, "residual"
# the pre-LN residual head; the output layer's initial weight times head_readout_gain), recorded in the recurrent
# contract's mlp_head. Fresh training only.
# 198 (Newton port, user 12-20): the rope field's forward once per control step - at its last physics substep over every
# environment, the earlier substep ticks and the observation refreshes composing their own s_k, depth_k and w_k with the
# held e, a reset's or restore's rows recomputed (padded to powers of two from 16); ROPE_FIELD_RULE["evaluation"] in the
# stage contract. Fresh training only.
# 199 (Newton port, user 12-20 "故障终止了这个不计入这一个环境不就行了", "故障直接结束这个环境的都不要了啊"): a solver fault
# discards its episode - the endings before it are dropped for the faulted environments (no failure, no time-out,
# success masked), the fault keeps its done, and SAPG leaves every step of the episode in the rollout out of every loss
# (zero advantage outside the normalization's moments and the advantage scale's fit, zero entropy and bound terms, the
# critic's value its target, no split-teacher label, outside the value normalization's statistics); njmax 2048 per world
# (measured peak demand 1056 rows, 12-20).
# Fresh training only.
# 200 (user 12-20): agent.critic_lstm_square_decay - the critic's LSTM matrices under the actor's square decay
# W <- W * (1 - kappa * (lr / r0)^2) at the critic's fixed rate and r0 of its LSTM (configure_lstm_square_decay per role;
# the recurrent PPO contract's lstm_square_decay gains critic_kappa when set). Fresh training only.
# 201 (user 12-20): agent.mlp_head - one head structure for the actor and the critic (core/rl/model/heads.py:
# plain / layernorm / residual, the residual head RESIDUAL_LAYOUT = 512 wide, 2 blocks of inner width 1152, both roles'
# readout gain READOUT_GAINS[mlp_head]); the models' own head / residual_blocks / head_readout_gain arguments are gone.
# Fresh training only.
# 202 (user 12-20): agent.mlp_head=residual_plain - the plain head's Linear layers and hidden_dims with a LayerNorm before
# every ELU and an identity skip where a hidden layer keeps its width (heads.PreNormLayer), readout gain 0.10; the
# head contract records its form. Fresh training only.
# 203 (Newton port, 12-20, P3's startup branch merged; its own bump was 199 on a parallel line): the contracts and the
# pool codec record the derived tables by their header digests (checked offline; a training start reads no table whole
# to hash it): the reference table's (reference_table_digest, table_digest), the hand-patch table's (v5 arrays:
# patches_digest, patches.digest) and the arm start / grasp-height tables' (their file sha256s, from the headers).
# Fresh training only.
# 204 (user 12-20, approved for the next launch): agent.mlp_head=resnet replaces residual_plain (202) - a staged pre-LN
# residual stream from LayerNorm(h_t) over hidden_dims without an input Linear (heads.StreamLayer: identity skips within
# a run of equal widths, a bias-free projection at a width change, the block embedding into layer 1's branch Linear, a
# final LayerNorm, no activation before the output Linear), readout gain 0.08; the head contract records the stream
# start, the skips and the form. Fresh training only.
# 206 (user 12-20, step 6): agent.actor_head_square_decay / critic_head_square_decay - each hidden Linear weight of a
# role's MLP head in its own optimizer group <role>_head_<k> under the LSTM's square decay, W <- W * (1 - kappa * (lr /
# r0)^2) with r0 = 1 / sqrt(3 * fan_in) the initialization's rms from the tensor's shape, the same on every rank (the
# training contract's head_square_decay records kappa, the tensors and their r0; the optimizer's groups gain the head
# groups). 205 is skipped: the abandoned readout reparameterization (head-fix branch) and the first step-6 launch, which
# measured each rank's own draw and stopped at the setup agreement, used it; no 205 checkpoint exists. Fresh training
# only.
# 208 (user 12-20, the head diagnosis): agent.actor_mlp_head / agent.critic_mlp_head - each role's own head structure
# replaces the one agent.mlp_head of both roles (each role's recurrent contract records its head's kind, readout gain
# and widths); the head kind "postln" (the resnet stages and shortcuts with an affine LayerNorm after every addition,
# no extra final LayerNorm, readout gain 0.08). 207 is skipped: step 7's normalized-projection head (branch
# port-p2/head-projnorm-20261220, unmerged) used it. Fresh training only.
# 209 (user 12-20): agent.actor_readout_gain / agent.critic_readout_gain - each role's readout gain (the output Linear's
# initial weight times it) is an explicit configured value in place of the per-kind lookup (heads.READOUT_GAINS, gone);
# the defaults are the plain heads' 1.0, so a resnet / postln / residual run sets 0.08 and a layernorm run 0.10 to start
# as before; each role's head contract records the configured gain. Fresh training only.
# 210 (user 12-21, the table B phase doubled): the B rows B0 .. B9 pay 15 each (ladder.B_ROW_UNITS; the A rows keep 7.5,
# ladder.A_ROW_UNITS), the final hold B10 100 (was 50); every ladder-B guidance rate of best_progress.QUANTITIES twice
# its value (the palm, the recall, the finger families, the joints, the live depth, the approach excess, the contact
# hold), the ladder-A rates, the lift rows, row 12 and the height record unchanged. Fresh training only.
# 211 (user 12-21): the top-row cap of the native near starts - among a (physics bin, grasp) group's near pairs those
# starting at the top B row (B9) hold at most arm_starts.NEAR_TOP_ROW_SHARE_CAP = 0.18802 of its near weight (global B9
# share 0.20 with the top-only groups; the near start row table per (orientation, level) pair,
# near_start_row_table_path), every other pair in proportion; the continuation
# pool's original share back to 0.7 (30 % continuation lanes). Fresh training only.
CHECKPOINT_SCHEMA_VERSION = 211
INFOS_KEY = "functional_grasping"
UPSTREAM_KEYS = ("actor_state_dict", "critic_state_dict", "optimizer_state_dict", "iter", "infos")
CORE_STATE_SECTIONS = ("target_sampler",)


class IncompatibleCheckpoint(ValueError):
    """Checkpoint content cannot be installed in this run."""


@dataclass(frozen=True)
class CheckpointHeader:
    stage: str
    contract: dict
    state: dict
    provenance: list


def json_compatible(value) -> bool:
    """Only finite JSON values with string mapping keys are accepted."""
    if value is None or type(value) in (str, int, bool):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(json_compatible(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and json_compatible(item) for key, item in value.items())
    return False


def read_header(loaded: dict) -> CheckpointHeader:
    """Validate the format before a model or component can be changed."""
    if not isinstance(loaded, dict):
        raise IncompatibleCheckpoint("Checkpoint must be a dictionary")
    for key in UPSTREAM_KEYS:
        if key not in loaded:
            raise IncompatibleCheckpoint(f"Checkpoint is missing {key}")
    for key in UPSTREAM_KEYS[:3]:
        if not isinstance(loaded[key], dict):
            raise IncompatibleCheckpoint(f"Checkpoint {key} must be a dictionary")
    if type(loaded["iter"]) is not int or loaded["iter"] < 0:
        raise IncompatibleCheckpoint("Checkpoint iter must be a nonnegative integer")
    infos = loaded["infos"]
    header = infos.get(INFOS_KEY) if isinstance(infos, dict) else None
    if not isinstance(header, dict) or type(header.get("schema_version")) is not int or header["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise IncompatibleCheckpoint(f"Unsupported checkpoint format: expected {INFOS_KEY}.schema_version={CHECKPOINT_SCHEMA_VERSION}; "
                                     "schema 1 checkpoints load at git tag checkpoint-schema-v1, "
                                     "schema 2 checkpoints at git tag checkpoint-schema-v2, "
                                     "schema 3 checkpoints at git tag checkpoint-schema-v3, "
                                     "schema 4 checkpoints (SAPG block identity after the actor's recurrence, adaptive "
                                     "follower coupling) at commit 92f2a18, "
                                     "schema 5 checkpoints (SAPG contract without the borrowed rows' centre) at commit "
                                     "093fd44, "
                                     "schema 6 checkpoints (SAPG contract without the borrowed rows' estimator) at "
                                     "commit 68b0b9a, "
                                     "schema 7 checkpoints (SAPG contract without the unweighted borrowed estimator "
                                     "and surrogate) at commit fb7faae, "
                                     "schema 8 checkpoints (the balanced failure ramp on the success share of all "
                                     "starts) at commit 65651b2, "
                                     "schema 9 checkpoints (the AC100 port, exp/ac100-newsapg-20261113) at commit "
                                     "6446ec5, "
                                     "schema 10 checkpoints (the hand feed-forward without the hard-stop drive "
                                     "rejection) at commit 8e24031 (the hover-ramp line), c7b9e71 (the one-run "
                                     "recipe with the v3 reference table) or f84faad1 (main's M11 recipe at 20 Hz, "
                                     "one parent of the merge into schema 25), "
                                     "schema 11 checkpoints (the AC100 hover-ramp port, "
                                     "exp/ac100-newsapg-hover-20261114) at commit 9f5a109, "
                                     "schema 12 checkpoints (the hard-stop drive rejection on the hover-ramp line, "
                                     "exp/stop-reject-20261115) at commit c5b84f1, "
                                     "schema 13 checkpoints (the 20 Hz control rate, gamma 0.999, on the one-run recipe "
                                     "with the hard-stop rejection, without the actor's std form, "
                                     "exp/main0-newsapg-v3ref-stopreject-20261115) at commit d7718e5, "
                                     "schema 14 checkpoints (two lines numbered independently) at commit 9454510 (the "
                                     "60 Hz control line with gamma 0.998 without the actor's std form, "
                                     "exp/hz60-g998-20261115, this line's parent) or 7620fb5 (the frozen object-shape "
                                     "inputs on the 20 Hz one-run recipe line, "
                                     "exp/main0-newsapg-v3ref-stopreject-glc-20261115), "
                                     "schema 15 checkpoints (the 20 Hz one-run recipe line with the actor's std form, "
                                     "exp/main0-newsapg-v3ref-stopreject-blockstd-20261115) at commit aac2cea, "
                                     "schema 16 checkpoints (the actor's std form on main's 20 Hz SAPG structure, "
                                     "exp/main0-blockstd-20261115) at commit e2bb30e, "
                                     "schema 17 checkpoints (the 60 Hz line with the actor's std form, the hard-stop "
                                     "rejection and the SAPG actor's identity at its LSTM input with the all-block "
                                     "memory bank, exp/hz60-g998-blockstd-20261116, this line's parent) at commit "
                                     "e77ac52 or 2517df0 (exp/ctx-dr-pilot100-blockstd-20261115), "
                                     "schema 18 checkpoints (AdjustOnTable without deterministic lanes, the other "
                                     "stages with them, exp/hz60-no-eval-lanes-20261116) at commit d8a64c0, "
                                     "schema 19 checkpoints (two lines numbered independently) at commit 81d89a8 (the "
                                     "hard-stop rejection, the block memory bank and the std heads deleted, the "
                                     "deterministic lanes kept, exp/hz60-baseline-20261116) or e4a0687 (no stage with "
                                     "deterministic lanes on the bank and std-head structure, "
                                     "exp/hz60-no-eval-lanes-20261116), "
                                     "schema 20 checkpoints (the actor's std vector in the actor's Adam group at the "
                                     "KL-adaptive rate, no std group) at commit 8e1a9f0 (exp/hz60-baseline-20261116), "
                                     "3286aa9 (perf/hz60-scale1000-20261117) or a37cfce "
                                     "(exp/hz60-baseline-scale1000-20261117), "
                                     "schema 21 checkpoints (the continuation pools' float32 state with the episode's "
                                     "target id, rounded above 2^24) at commit 6121461f, "
                                     "schema 22 checkpoints (the AdjustOnTable hand calibrations at 256 samples, the "
                                     "244th order statistic) at commit 5c557941, "
                                     "schema 23 checkpoints (the 64-sample hand calibrations that discarded a target's "
                                     "early holds when its stage-8 collection started) at commit 59fd4b39, "
                                     "schema 24 checkpoints (the 60 Hz one-run baseline without M11, "
                                     "exp/hz60-baseline-scale1000-20261117, the other parent of the merge into schema "
                                     "25) at commit 608b4e3a, "
                                     "schema 25 checkpoints (the critic without the value normalization: raw "
                                     "reward-unit regression, no statistics in its state dict) at commit 74aa0c02, "
                                     "schema 26 checkpoints (the actor's and the critic's trainable PointNet++ object "
                                     "encoders, no frozen object shape or hand-object geometry) at commit bccf0d85 or "
                                     "c261a829 (the AdjustOnTable hand calibration from success holds at stage 8.0, the "
                                     "8.1 practice with the first hand tick's band and the hand potential), "
                                     "schema 27 to 31 checkpoints (three lines numbered independently from the stage-8 "
                                     "line 2a03b80b): the PointNet++ sensing line at commit 826dcaaf (schema 29: the "
                                     "11-column sensing context), de20888f (schema 30: an AdjustOnTable critic without "
                                     "the actor's measured inputs) or bad5a6f1 (schema 31), the frozen object shape "
                                     "and hand-object token line without the sensing model at commit a62ea60e (schema "
                                     "30), the FR3-mounted hand without the sensing randomization at commit f53dd6cd "
                                     "(schema 28, feat/fr3-arm-20261119), "
                                     "schema 32 checkpoints (the FR3-mounted hand with the default sensing and physics "
                                     "randomization; continuation-pool frames without the episode's sensing state, lift "
                                     "command and physics draws) of feat/fr3-dr-20261120 at commit 12ed7ef2, "
                                     "schema 33 checkpoints (the floating hand with the frozen object shape and the "
                                     "measured hand-object tokens) of feat/dr-c3-20261120 at commit be513ddc, "
                                     "schema 34 checkpoints (the floating hand's continuation-pool frames with the "
                                     "episode's sensing state, lift command and physics draws) of "
                                     "feat/dr-additions-20261120 at commit f268dac0, "
                                     "schema 35 checkpoints (the FR3-mounted hand on the PhysX implicit joint drive with "
                                     "the DR line's pool restore and the C3 encoder) of feat/fr3-dr-c3-20261120 at "
                                     "commit 66d006b1, "
                                     "schema 36 checkpoints (the FR3 in torque-mode joint impedance without the pool "
                                     "restore of the sensing state and the physics draws, nor the C3 encoder) of "
                                     "feat/fr3-impedance-20261120 at commit da0f7c4f, "
                                     "schema 37 checkpoints (the FR3 + DR + C3 line: the continuation pool's rows inside "
                                     "model_N.pt, each restored with its stored pre-observation LSTM memory, no burn-in; "
                                     "a critic without the hand-object geometry) of feat/fr3-dr-c3-20261120 at commits "
                                     "e5f3fa56 / fc768490, "
                                     "schema 38 checkpoints (the object pose's age and the tracking-loss state without "
                                     "the critic's hand-object geometry) of feat/fr3-dr-c3-20261120 at commit 21c8bd13, "
                                     "or (the pool burn-in without the age input) of feat/pool-burnin-20261121 at commit "
                                     "d9391581, "
                                     "schema 50 checkpoints (the critic's hand-object geometry without the age input) of "
                                     "feat/critic-true-geometry-20261121 at commit 87fa9063, "
                                     "schema 51 checkpoints (the age input and the critic's hand-object geometry, the "
                                     "pool's rows inside model_N.pt, no burn-in) of feat/fr3-dr-c3-20261120 at commit "
                                     "5a049beb, "
                                     "schema 52 checkpoints (the lift command a raw tail group, outside the running "
                                     "normalizer) of feat/fr3-dr-c3-20261120 at commit 809cfa87, "
                                     "schema 53 checkpoints (only the lift command of the live inputs running-"
                                     "normalized) of feat/fr3-dr-c3-20261120 at commit 638b3659, "
                                     "schema 54 checkpoints (the two-column lift command H_abs and z_ee, without the "
                                     "remaining rise) of feat/fr3-dr-c3-20261120 at commit 22cf8abf, "
                                     "schema 55 checkpoints (the three-column lift command, the height record) of "
                                     "feat/fr3-dr-c3-20261120 at commit a2526f73, "
                                     "schema 57 checkpoints (the joint-angle hand potential, the guidance without "
                                     "free_way_v2) of feat/fr3-early-lift-20261122 at commit a11d6bef, "
                                     "schema 55 / 56 checkpoints of exp/way-potential-20261122 (free_way_v2 / the "
                                     "finger-node hand term on the 5ee43a9a line) at commits 98202381 / 2d92ef80, "
                                     "schema 58 checkpoints (the joint-angle course ladder with stage 0 and the hand "
                                     "ticks, N / K) of exp/fr3-nodes-20261123 at commit 01293ba8, "
                                     "schema 59 checkpoints (the unfiltered per-step requests) of exp/fr3-nodes-20261123 at "
                                     "commit 2283ec7d, schema 58 checkpoints (the command filter on the a11d6bef course) "
                                     "of exp/kla-ema-F-20261123 at commit 024e0fd9, schema 60 checkpoints (the hand potential 4 x 0.5 "
                                     "(P + D)) of exp/fr3-nodes-20261123 at commit 6ffc59c7, schema 61 checkpoints (the 14-node hand "
                                     "shaping without the joint-angle potential) at commit 17b5b72f, schema 62 checkpoints (the 14-node "
                                     "gate) at commit afa68cc6, schema 63 checkpoints (the per-episode reference "
                                     "errors) at commit e8b0d627, schema 64 checkpoints (no stage 0) at commit "
                                     "c79d0694, schema 65 checkpoints (the 15-node gate in the palm's bands, the "
                                     "joint-angle weight 0.5) at commit f83939fa, schema 66 checkpoints (the two-finger stage-0 "
                                     "certificate) at commit ad1c74c2, schema 67 checkpoints (the geometric node "
                                     "angle band and the finger-angle shaping at every stage) at commit 1ae387b4, "
                                     "schema 68 checkpoints (one final stage 11 with P and the carried-weight record) "
                                     "at commit 997edcd8, "
                                     "schema 69 checkpoints (stage 7's endpoint margin grading the pad angle against "
                                     "stage 8's 40 deg, the pad angle bands 40 / 20 / 10 deg) at commit 6f71b66c or "
                                     "79d6f30a; the run aot_fr3_s8's continue "
                                     "once through scripts/functional_grasping/adjustontable/"
                                     "continue_aot_fr3_s8_schema70.py, schema 94 checkpoints (the v2 objects' "
                                     "effective density and filler boxes, the TargetSet newton_pilot100x10) at "
                                     "commit 5608c5ef")
    for key in ("stage", "contract", "state", "provenance"):
        if key not in header:
            raise IncompatibleCheckpoint(f"Checkpoint {INFOS_KEY} is missing {key}")
    if not isinstance(header["stage"], str) or not header["stage"]:
        raise IncompatibleCheckpoint("Checkpoint stage must be a nonempty string")
    contract = header["contract"]
    if not isinstance(contract, dict) or set(contract) != {"shared", "stage", "training"} or not all(isinstance(value, dict) for value in contract.values()) or not json_compatible(contract):
        raise IncompatibleCheckpoint("Checkpoint contract must contain JSON-compatible shared, stage and training dictionaries")
    state = header["state"]
    if not isinstance(state, dict) or not all(isinstance(key, str) for key in state):
        raise IncompatibleCheckpoint("Checkpoint state must be a dictionary with string keys")
    missing = set(CORE_STATE_SECTIONS) - set(state)
    if missing:
        raise IncompatibleCheckpoint(f"Checkpoint state is missing {sorted(missing)}")
    provenance = header["provenance"]
    if not isinstance(provenance, list) or not all(isinstance(event, dict) for event in provenance) or not json_compatible(provenance):
        raise IncompatibleCheckpoint("Checkpoint provenance must be a JSON-compatible list of event dictionaries")
    return CheckpointHeader(header["stage"], contract, state, provenance)
