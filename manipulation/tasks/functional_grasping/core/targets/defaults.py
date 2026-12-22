"""Target sets for new runs. Frozen experiments select their own set explicitly."""
ADJUSTONTABLE_TARGET_SET = "newton_pilot100x10_restmodes"
# The target sets whose objects carry a prop mass and that bring their own input tables, by content digest.
PROP_MASS_DIGESTS = frozenset((
    "afa6b50155a7bfb26f58b25faf71bde4fe37e2ff052e41b013b4d26c5095cf78",
    "57aaaa551a0f550fe0c7e6f3a31109859c28fe376b5e8a5d3202282aa66cc75a",
))
# All their subsets use the same observation scale. The largest palm coordinate is 0.29586637 m.
SET_TARGET_POSITION_INPUT_SCALE_M = 0.30
ADJUSTONTABLE_ARTIFACTS = {
    "settled_pose_bank_path": "derived_input/settled_pose_bank",
    "arm_start_table_path": "derived_input/arm_start_columns",
    "arm_grasp_height_table_path": "derived_input/arm_grasp_height_columns",
}
SET_HAND_TABLES = {
    "hand_node_way_table_path": "hand_node_way_table.npz",
    "hand_tip_way_table_path": "hand_tip_way_table.npz",
    # The whole-hand rope field's directory (HAND_ROPE_FIELD_FILES; stages/adjustontable/hand_rope.py).
    "hand_rope_field_path": "hand_rope_field",
}
HAND_ROPE_FIELD_FILES = {"field": "field.ts", "lookup": "lookup.pt", "checks": "checks.json"}

# The floating-hand stages have their own contact and search inputs.
DEFAULT_TARGET_SET = "sharpa_s011_contact"
DEFAULT_SEARCH_TARGET_SET = "sharpa_s011_contact_search"
STAGE_TARGET_SETS = {
    "contact_sapg": DEFAULT_TARGET_SET,
    "grasp": DEFAULT_TARGET_SET,
    "adjustontable": ADJUSTONTABLE_TARGET_SET,
    "pose_search": DEFAULT_SEARCH_TARGET_SET,
}
