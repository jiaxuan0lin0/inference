"""Default references are the measured contact poses used by the 2026-10-27 A recipe."""
DEFAULT_TARGET_SET = "sharpa_s011_contact"
DEFAULT_SEARCH_TARGET_SET = "sharpa_s011_contact_search"
# AdjustOnTable (the FR3 only, 11-26): the rest-mode set - its v6 arm start tables and hand-node way grids are built;
# sharpa_s011_contact has neither.
ADJUSTONTABLE_TARGET_SET = "newton_pilot100x10_restmodes"
STAGE_TARGET_SETS = {
    "contact_sapg": DEFAULT_TARGET_SET,
    "grasp": DEFAULT_TARGET_SET,
    "adjustontable": ADJUSTONTABLE_TARGET_SET,
    "pose_search": DEFAULT_SEARCH_TARGET_SET,
}
