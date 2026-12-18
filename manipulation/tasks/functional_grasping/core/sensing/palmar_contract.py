

"""Simulator-independent identity of the reviewed whole-finger contact rule."""


# 12-16: right_pinky_MC on the high-fidelity hulls, its labels transferred from the reviewed ones (user-approved).
PALMAR_ANNOTATION_SHA256 = "c6a731246a34848b1009d31c3dd3760ef58e87d0afda8e24b0b6310619e33198"


PALMAR_SOURCE_ANNOTATION_SHA256 = "c98c802719f772d7e3f3ce6dea062bc1e3ab437f90613ffb2abd39d3926628b5"


PALMAR_ANNOTATION_SCHEMA_VERSION = 1


PALMAR_CLASSIFICATION_REVISION = "closest_cooked_collision_triangle_inner_side_region_compatible_normal"


PALMAR_ACCEPTED_SURFACE_LABELS = ("palmar", "side")


PALMAR_BOUNDARY_TOLERANCE_M = 1.0e-6


PALMAR_NORMAL_AGREEMENT_MIN = 0.0


PALMAR_SURFACE_CONTRACT = {
    "annotation_sha256": PALMAR_ANNOTATION_SHA256,
    "source_annotation_sha256": PALMAR_SOURCE_ANNOTATION_SHA256,
    "annotation_schema_version": PALMAR_ANNOTATION_SCHEMA_VERSION,
    "classification_revision": PALMAR_CLASSIFICATION_REVISION,
    "cross_label_tie_tolerance_m": PALMAR_BOUNDARY_TOLERANCE_M,
    "normal_agreement_exclusive_min": PALMAR_NORMAL_AGREEMENT_MIN,
    "normal_consistency": "any_compatible_same_acceptance_region_face_within_tie_band",
    "distance_gate": None,
    "accepted_contact_partner": "Object",
    "accepted_surface_labels": list(PALMAR_ACCEPTED_SURFACE_LABELS),
    "force_aggregation": "sum_absolute_contact_normal_load_per_distinct_finger",
    "finger_force_threshold_n": 0.1,
    "palm_counts_as_finger": False,
}

