"""Selected palm Jacobian with a reset-scoped cache of link-local COM offsets."""
from collections.abc import Sequence

import torch
import warp as wp

from isaaclab.utils.math import matrix_from_quat, quat_inv

from .static_com import mark_static_com_fresh


@wp.kernel
def palm_jacobian(
    poses: wp.array2d(dtype=wp.transformf),
    com: wp.array2d(dtype=wp.vec3f),
    src: wp.array4d(dtype=wp.float32),
    joint_ids: wp.array(dtype=wp.int32),
    body: int,
    jac_body: int,
    dst: wp.array3d(dtype=wp.float32),
):
    n, column = wp.tid()
    dof = joint_ids[column]
    c_world = wp.quat_rotate(wp.transform_get_rotation(poses[n, body]), com[n, body])
    linear = wp.vec3(src[n, jac_body, 0, dof], src[n, jac_body, 1, dof], src[n, jac_body, 2, dof])
    angular = wp.vec3(src[n, jac_body, 3, dof], src[n, jac_body, 4, dof], src[n, jac_body, 5, dof])
    linear = linear - wp.cross(angular, c_world)
    for row in range(3):
        dst[n, row, column] = linear[row]
        dst[n, row + 3, column] = angular[row]


class CachedPalmJacobian:
    """Compute only the controlled columns; keep dynamic poses/Jacobians fresh.

    COM offsets are physical parameters in each link's local frame, not world
    positions. Cache them until ``invalidate`` is called after a reset or COM
    parameter change. Each environment retains its own offset. The returned
    tensor is a reusable buffer, intended for immediate controller consumption.
    """

    def __init__(self, num_envs: int, body_id: int, jacobian_body_id: int,
                 joint_ids: Sequence[int], device: str | torch.device, *, cache_com: bool = True):
        self.body_id = body_id
        self.jacobian_body_id = jacobian_body_id
        self.device = torch.device(device)
        self.cache_com = cache_com
        self.joint_ids = wp.array(list(joint_ids), dtype=wp.int32, device=str(self.device))
        self.output = torch.empty((num_envs, 6, len(joint_ids)), device=self.device)
        self._world_jacobian = torch.empty_like(self.output)
        self._world_wp = wp.from_torch(self._world_jacobian)
        self._com_tensor = None
        self._com_wp = None

    def invalidate(self) -> None:
        """Refresh COM offsets lazily on the next compute, after reset events."""
        self._com_tensor = None
        self._com_wp = None

    def compute(self, data) -> torch.Tensor:
        poses = data.body_link_pose_w.warp
        if not self.cache_com:
            com = data.body_com_pos_b.warp
        elif self._com_wp is None:
            mark_static_com_fresh(data)
            self._com_tensor = data.body_com_pos_b.torch.clone()
            self._com_wp = wp.from_torch(self._com_tensor, dtype=wp.vec3f)
            com = self._com_wp
        else:
            com = self._com_wp
        src = data.body_com_jacobian_w.warp
        # Zero-copy Torch/Warp buffers must be produced on the consumer stream.
        stream = (wp.stream_from_torch(torch.cuda.current_stream(self.device))
                  if self.device.type == "cuda" else None)
        wp.launch(
            palm_jacobian, dim=(self.output.shape[0], self.output.shape[2]),
            inputs=[poses, com, src, self.joint_ids,
                    self.body_id, self.jacobian_body_id],
            outputs=[self._world_wp], device=str(self.device), stream=stream,
        )
        # Preserve the original matrix construction and bmm arithmetic. Fusing
        # quaternion rotation into the shift changes rounding, which an ill-
        # conditioned IK solve can amplify even for tiny Jacobian differences.
        rotation = matrix_from_quat(quat_inv(data.root_quat_w.torch))
        self.output[:, :3, :] = torch.bmm(rotation, self._world_jacobian[:, :3, :])
        self.output[:, 3:, :] = torch.bmm(rotation, self._world_jacobian[:, 3:, :])
        return self.output
