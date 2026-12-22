
from __future__ import annotations

import torch
from rsl_rl.modules import EmpiricalNormalization
from torch import nn


def distributed_batch_moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    shape = (1, *x.shape[1:])
    if x.shape[0]:
        variance, mean = torch.var_mean(x.double(), dim=0, correction=0, keepdim=True)
        m2 = variance * x.shape[0]
    else:
        mean = torch.zeros(shape, device=x.device, dtype=torch.float64)
        m2 = torch.zeros_like(mean)
    summary = torch.cat((mean.new_tensor([x.shape[0]]), mean.flatten(), m2.flatten()))
    gathered = [torch.empty_like(summary) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(gathered, summary)
    moments = torch.stack(gathered)
    counts = moments[:, :1]
    count = counts.sum()
    width = mean.numel()
    means = moments[:, 1 : 1 + width]
    global_mean = (counts * means).sum(dim=0) / count.clamp_min(1)
    global_m2 = (
        moments[:, 1 + width :] + counts * (means - global_mean).square()
    ).sum(dim=0)
    return count.to(torch.long), global_mean.reshape(shape), global_m2.reshape(shape)


class DistributedEmpiricalNormalization(EmpiricalNormalization):

    @torch.jit.unused
    def update(self, x: torch.Tensor) -> None:
        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1:
            return super().update(x)
        if not self.training or (self.until is not None and self.count >= self.until):
            return
        with torch.no_grad():
            count, mean, m2 = distributed_batch_moments(x)
            previous_count = self.count.clone()
            total = previous_count + count
            denominator = total.clamp_min(1)
            delta = mean - self._mean.double()
            updated_mean = self._mean.double() + delta * (count.double() / denominator)
            updated_m2 = (
                self._var.double() * previous_count
                + m2
                + delta.square() * (previous_count.double() * count / denominator)
            )
            self.count.copy_(total)
            self._mean.copy_(updated_mean)
            # Preserve the initial variance for an all-empty population without
            # reading a CUDA scalar back to the host on every simulator step.
            self._var.copy_(torch.where(count > 0, (updated_m2 / denominator).clamp_min(0), self._var))
            self._std.copy_(self._var.sqrt())


class GoalErrorAwareNormalization(DistributedEmpiricalNormalization):
    """Running normalization whose goal error magnitude columns keep their own count. The columns are
    ``segment_widths`` consecutive segments (one by default), each ending with its magnitude columns: the critic's
    simulated policy group and its copies of the actor's measured one (model.normalized_selections) share the
    statistics' layout and counts, every column its own mean and variance. The last ``plain_dim`` columns follow the
    segments (model.normalized_columns) and belong to the general statistics: the general count, their own mean and
    variance. (Until 12-08 the policy group ended with two goal progress columns of their own count.)"""

    def __init__(self, shape: int, goal_error_magnitude_dim: int, *, segment_widths=None, plain_dim: int = 0,
                 **kwargs) -> None:
        super().__init__(shape, **kwargs)
        plain = int(plain_dim)
        widths = (int(shape) - plain,) if segment_widths is None else tuple(int(width) for width in segment_widths)
        if plain < 0 or sum(widths) + plain != int(shape) or any(width < goal_error_magnitude_dim for width in widths):
            raise ValueError("The normalization segments and plain columns must cover its width, each segment ending "
                             "with the magnitude columns.")
        general, magnitude, start = [], [], 0
        for width in widths:
            end = start + width
            general.append(slice(start, end - goal_error_magnitude_dim))
            magnitude.append(slice(end - goal_error_magnitude_dim, end))
            start = end
        if plain:
            general.append(slice(start, start + plain))
        self._segment_columns = (general, magnitude)
        self.register_buffer("goal_error_magnitude_count", torch.tensor(0, dtype=torch.long))

    @torch.jit.unused
    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if not self.training:
            return
        distributed = torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1
        if distributed:
            batch_count, mean, m2 = distributed_batch_moments(x)
        else:
            if x.shape[0] == 0:
                return
            batch_count = x.shape[0]
            mean = x.mean(dim=0, keepdim=True)
            variance = x.var(dim=0, unbiased=False, keepdim=True)
        general, magnitude = self._segment_columns
        for segments, count in ((general, self.count), (magnitude, self.goal_error_magnitude_count)):
            if self.until is not None and count >= self.until:
                continue
            if distributed:
                previous_count = count.clone()
                count.add_(batch_count)
                denominator = count.clamp_min(1)
            else:
                # Match upstream arithmetic exactly for the original columns.
                count.add_(batch_count)
                rate = batch_count / count
            for columns in segments:
                old_mean, old_var = self._mean[:, columns], self._var[:, columns]
                if distributed:
                    delta = mean[:, columns] - old_mean.double()
                    updated_mean = old_mean.double() + delta * (batch_count.double() / denominator)
                    updated_m2 = (old_var.double() * previous_count + m2[:, columns]
                                  + delta.square() * (previous_count.double() * batch_count / denominator))
                    old_mean.copy_(updated_mean)
                    old_var.copy_(torch.where(batch_count > 0, (updated_m2 / denominator).clamp_min(0), old_var))
                else:
                    delta = mean[:, columns] - old_mean
                    old_mean.add_(rate * delta)
                    old_var.add_(rate * (variance[:, columns] - old_var + delta * (mean[:, columns] - old_mean)))
                self._std[:, columns].copy_(old_var.sqrt())


def enable_distributed_normalization(model: nn.Module) -> None:

    for name, child in list(model.named_children()):
        if isinstance(child, EmpiricalNormalization) and not isinstance(child, DistributedEmpiricalNormalization):
            replacement = DistributedEmpiricalNormalization(
                child._mean.shape[1:], eps=child.eps, until=child.until
            ).to(device=child._mean.device, dtype=child._mean.dtype)
            replacement.load_state_dict(child.state_dict())
            replacement.train(child.training)
            setattr(model, name, replacement)
        else:
            enable_distributed_normalization(child)


def normalize_distributed_advantages(advantages: torch.Tensor) -> torch.Tensor:

    count, mean, m2 = distributed_batch_moments(advantages.reshape(-1, 1))
    std = (m2 / (count - 1).clamp_min(1)).sqrt()
    return (advantages - mean.to(advantages.dtype).reshape(())) / (
        std.to(advantages.dtype).reshape(()) + 1e-8
    )


def normalize_valid_advantages(advantages: torch.Tensor, valid: torch.Tensor, distributed: bool) -> torch.Tensor:
    """``advantages`` (n,) normalized by the mean and the unbiased std of its ``valid`` rows (every rank's with
    ``distributed``), the other rows 0: a discarded episode's step (a solver fault, core/newton/solver_health.py) neither
    enters the moments nor carries an advantage. Masked sums (selects, so any value of an invalid row stays out), no
    host synchronization."""
    zero = advantages.new_zeros((), dtype=torch.float64)
    x = torch.where(valid, advantages.double(), zero)
    count = valid.sum(dtype=torch.float64)
    mean = x.sum() / count.clamp_min(1.0)
    m2 = torch.where(valid, (x - mean).square(), zero).sum()
    if distributed:
        summary = torch.stack((count, mean, m2))
        gathered = [torch.empty_like(summary) for _ in range(torch.distributed.get_world_size())]
        torch.distributed.all_gather(gathered, summary)
        counts, means, m2s = torch.stack(gathered).unbind(-1)
        count = counts.sum()
        mean = (counts * means).sum() / count.clamp_min(1.0)
        m2 = (m2s + counts * (means - mean).square()).sum()
    std = (m2 / (count - 1.0).clamp_min(1.0)).sqrt()
    normalized = (advantages - mean.to(advantages.dtype)) / (std.to(advantages.dtype) + 1e-8)
    return torch.where(valid, normalized, torch.zeros_like(normalized))


@torch.no_grad()
def synchronize_batch_norm_buffers(*models: nn.Module) -> None:

    groups: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for model in models:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                for buffer in (module.running_mean, module.running_var, module.num_batches_tracked):
                    if buffer is not None:
                        groups.setdefault((buffer.device, buffer.dtype), []).append(buffer)
    for buffers in groups.values():
        packed = torch.cat([buffer.reshape(-1) for buffer in buffers])
        torch.distributed.broadcast(packed, src=0)
        offset = 0
        for buffer in buffers:
            buffer.copy_(packed[offset : offset + buffer.numel()].reshape_as(buffer))
            offset += buffer.numel()
