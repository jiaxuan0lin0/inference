"""Frozen object-shape inputs of the policy: the precomputed table of the frozen v2 encoder's global object codes
(policy_table.py) and the hand keypoints in the USD hand's link frames (keypoints.py).

The encoder itself is not part of this package: it was trained and applied offline (the table builder of
exp/hr-shape-20261109 / exp/lstm-sapg-d2-pointcloud-20261108, ``shape/policy_table.py build_policy_shape_table``); a new
object is encoded there, outside the training environment, and the environment only reads the table.
"""
