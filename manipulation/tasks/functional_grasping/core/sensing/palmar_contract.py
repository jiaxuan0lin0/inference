

"""Simulator-independent identity of the reviewed whole-finger contact rule."""


# 12-16: right_pinky_MC on the high-fidelity hulls, its labels transferred from the reviewed ones (user-approved).
# Schema 2 (Newton port, 12-18): the pad bindings are surfaces of their DP bodies, in the DP frame
# (scripts/functional_grasping/convert_pad_data_to_dp_frame.py; the reviewed labels unchanged).
# Schema 3 (12-18): the pad bindings on the Newton pad hulls (the physics' colliders, 0.4-0.6 mm from the old elastomer
# STL), their labels carried over with the congruent pad surface (scripts/functional_grasping/
# transfer_pad_labels_to_newton_hulls.py).
PALMAR_ANNOTATION_SHA256 = "54fb1be6410ac173d49710268ccfc7663e914b522c1c49c849a5d394c3ae0fac"


PALMAR_SOURCE_ANNOTATION_SHA256 = "c98c802719f772d7e3f3ce6dea062bc1e3ab437f90613ffb2abd39d3926628b5"


PALMAR_ANNOTATION_SCHEMA_VERSION = 3


# 12-18 Newton: the contact row's point in its body frame and the geometric contact normal (hand -> object); the
# reviewed faces mapped into the Newton carrier bodies (the pads into their DP bodies).
PALMAR_CLASSIFICATION_REVISION = "newton_body_frame_point_geometric_normal_closest_reviewed_triangle_inner_side_region"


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
    "force_aggregation": "sum_mjwarp_contact_normal_force_per_distinct_finger",
    "finger_force_threshold_n": 0.1,
    "palm_counts_as_finger": False,
}

