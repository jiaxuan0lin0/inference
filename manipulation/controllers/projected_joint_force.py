"""The force through each articulation joint on Newton / MuJoCo Warp: the incoming joint wrench of the last physics step
projected on the joint's DOF, from the joint-space forces of that step.

PhysX's ``get_dof_projected_joint_forces`` (the joint's incoming force projected on its DOF) has no Newton counterpart.
This reader sums the generalized forces MuJoCo Warp applies on each DOF through the joint itself:

- the actuator force ``qfrc_actuator`` (implicit position / velocity actuators: the FR3 joint PD),
- the applied force ``qfrc_applied`` (Newton's ``joint_f``: the Newton-executed hand PD + feed-forward and the arm's
  gravity compensation),
- the passive force ``qfrc_passive`` (joint damping and springs),
- the joint-space constraint rows of ``qfrc_constraint``: joint limits (the mechanical stops) and DOF dry friction
  (``frictionloss``). Contact rows are excluded: a contact loads a joint only through the joint's response to it,

less the force that accelerates the DOF's armature (rotor inertia, the joint's and its actuator's: MuJoCo Warp's
mass-matrix diagonal term) at the step's acceleration ``qacc``, which the armature takes before the link sees it. This
is the incoming joint wrench (``ArticulationData.body_joint_wrench``, which needs a per-step solver observable: +0.08 ms
per physics step at 256 worlds) projected on the axis, at rest and in motion (MuJoCo Warp's own identity,
``cdof . cfrc_int = qfrc_passive + qfrc_actuator + qfrc_applied + qfrc_constraint - armature qacc``), as PhysX's getter
projects the incoming link force. This reader costs two kernel launches when it is read and nothing per physics step;
no host synchronization, the index maps are built once.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.util_misc import dof_armature_total

_FRICTION_DOF = wp.constant(int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF))
_LIMIT_JOINT = wp.constant(int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT))


@wp.kernel
def _joint_space_force(
    qfrc_actuator: wp.array2d(dtype=wp.float32), qfrc_applied: wp.array2d(dtype=wp.float32),
    qfrc_passive: wp.array2d(dtype=wp.float32), qacc: wp.array2d(dtype=wp.float32), jnt_actuatorid: wp.array(dtype=int),
    dof_jntid: wp.array(dtype=int), dof_armature: wp.array2d(dtype=float), actuator_trntype: wp.array(dtype=int),
    actuator_trnid: wp.array(dtype=wp.vec2i), actuator_armature: wp.array2d(dtype=float),
    actuator_gear: wp.array2d(dtype=wp.spatial_vector), mjc_dof_to_newton_dof: wp.array2d(dtype=wp.int32),
    newton_dof_to_output: wp.array(dtype=wp.int32), output: wp.array(dtype=wp.float32),
):
    world, dof = wp.tid()
    newton_dof = mjc_dof_to_newton_dof[world, dof]
    if newton_dof < 0:
        return
    row = newton_dof_to_output[newton_dof]
    if row >= 0:
        armature = dof_armature_total(jnt_actuatorid, dof_jntid, dof_armature, actuator_trntype, actuator_trnid,
                                      actuator_armature, actuator_gear, world, dof)
        output[row] = (qfrc_actuator[world, dof] + qfrc_applied[world, dof] + qfrc_passive[world, dof]
                       - armature * qacc[world, dof])


@wp.kernel
def _joint_constraint_force(
    nefc: wp.array(dtype=wp.int32), efc_type: wp.array2d(dtype=wp.int32), efc_id: wp.array2d(dtype=wp.int32),
    efc_force: wp.array2d(dtype=wp.float32), efc_jacobian: wp.array3d(dtype=wp.float32),
    efc_rownnz: wp.array2d(dtype=wp.int32), efc_rowadr: wp.array2d(dtype=wp.int32),
    efc_colind: wp.array3d(dtype=wp.int32), sparse: bool, jnt_dofadr: wp.array(dtype=wp.int32),
    mjc_dof_to_newton_dof: wp.array2d(dtype=wp.int32), newton_dof_to_output: wp.array(dtype=wp.int32),
    output: wp.array(dtype=wp.float32),
):
    world, row = wp.tid()
    if row >= nefc[world]:
        return
    kind = efc_type[world, row]
    dof = int(-1)
    if kind == _LIMIT_JOINT:
        dof = jnt_dofadr[efc_id[world, row]]
    elif kind == _FRICTION_DOF:
        dof = efc_id[world, row]
    if dof < 0:
        return
    newton_dof = mjc_dof_to_newton_dof[world, dof]
    if newton_dof < 0:
        return
    out = newton_dof_to_output[newton_dof]
    if out < 0:
        return
    value = float(0.0)
    if sparse:
        start = efc_rowadr[world, row]
        for k in range(efc_rownnz[world, row]):
            if efc_colind[world, 0, start + k] == dof:
                value = efc_jacobian[world, 0, start + k]
    else:
        value = efc_jacobian[world, row, dof]
    wp.atomic_add(output, out, value * efc_force[world, row])


class ProjectedJointForce:
    """Per environment and articulation joint (Isaac Lab joint order) the generalized force through the joint in the
    last physics step [N m or N], (N, num_joints): actuator + applied + passive + joint-limit + DOF-friction forces, less
    armature x acceleration.

    Requires the MuJoCo Warp solver (Newton's ``SolverMuJoCo``)."""

    def __init__(self, articulation) -> None:
        backend = articulation._backend_manager.backend
        self._solver = backend.solver
        model = backend.model
        self._device = articulation.device
        self._shape = (articulation.num_instances, articulation.num_joints)
        # Newton DOF -> row of the flat (N x num_joints) output, -1 outside this articulation (startup only).
        art_ids = articulation.root_view.articulation_ids.numpy().reshape(articulation.num_instances, -1)[:, 0]
        first_joint = model.articulation_start.numpy()[art_ids]
        dof_start = model.joint_qd_start.numpy()[first_joint] + articulation.num_base_dofs
        data = articulation.data
        user_to_backend = (data.joint_ordering.user_to_backend.numpy() if data.has_joint_ordering
                           else np.arange(articulation.num_joints))
        dofs = dof_start[:, None] + np.asarray(user_to_backend)[None, :]
        inverse = np.full(model.joint_dof_count, -1, dtype=np.int32)
        inverse[dofs.reshape(-1)] = np.arange(dofs.size, dtype=np.int32)
        self._newton_dof_to_output = wp.array(inverse, dtype=wp.int32, device=self._device)
        self._jnt_dofadr = wp.array(self._solver.mj_model.jnt_dofadr, dtype=wp.int32, device=self._device)
        self._output = wp.zeros(dofs.size, dtype=wp.float32, device=self._device)
        self._torch = wp.to_torch(self._output).view(self._shape)

    def read(self) -> torch.Tensor:
        """The last physics step's joint forces (N, num_joints); a view of a buffer the next read overwrites."""
        solver = self._solver
        data, model = solver.mjw_data, solver.mjw_model
        efc = data.efc
        stream = wp.stream_from_torch(torch.cuda.current_stream(self._device))
        wp.launch(_joint_space_force, dim=data.qfrc_actuator.shape,
                  inputs=[data.qfrc_actuator, data.qfrc_applied, data.qfrc_passive, data.qacc, model.jnt_actuatorid,
                          model.dof_jntid, model.dof_armature, model.actuator_trntype, model.actuator_trnid,
                          model.actuator_armature, model.actuator_gear, solver.mjc_dof_to_newton_dof,
                          self._newton_dof_to_output], outputs=[self._output], device=self._device, stream=stream)
        sparse = efc.J.shape[1] == 1
        wp.launch(_joint_constraint_force, dim=efc.type.shape,
                  inputs=[data.nefc, efc.type, efc.id, efc.force, efc.J, efc.J_rownnz, efc.J_rowadr, efc.J_colind,
                          sparse, self._jnt_dofadr, solver.mjc_dof_to_newton_dof, self._newton_dof_to_output],
                  outputs=[self._output], device=self._device, stream=stream)
        return self._torch


def projected_joint_forces(articulation) -> torch.Tensor:
    """:class:`ProjectedJointForce` of ``articulation`` read now: built once per articulation, again after a rebuild of
    the backend's solver (a hard reset; its maps and buffers are the old solver's)."""
    reader = articulation.__dict__.get("_projected_joint_force")
    if reader is None or reader._solver is not articulation._backend_manager.backend.solver:
        reader = articulation._projected_joint_force = ProjectedJointForce(articulation)
    return reader.read()


__all__ = ["ProjectedJointForce", "projected_joint_forces"]
