"""The frozen v2 shape encoder's code, ported from exp/hr-shape-20261109 (460870906) ``shape/``.

The training tree reads the encoder's outputs from a precomputed table (manipulation/.../shape/policy_table.py) and has
no encoder; the runtime encodes a NEW object from its mesh, so it carries the builder's code: ``set_abstraction.py`` and
``pointnet2_torch.py`` unchanged, ``encoder.py`` the ``ShapeEncoder`` of ``shape/model.py`` and ``geometry.py`` the
cloud helpers of ``shape/geometry.py``, unchanged.
"""
