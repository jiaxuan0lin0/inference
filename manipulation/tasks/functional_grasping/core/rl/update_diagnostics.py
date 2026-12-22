"""Per-update optimisation diagnostics of the actor's and the critic's heads (user 12-20, for the head comparison runs:
plain vs layernorm vs residual, core/rl/model/heads.py), logged with the losses:

- ``explained_variance``: 1 - Var(R - V) / Var(R) over the rollout's raw returns R and stored values V, all ranks;
- ``saturation/<role>_layer<i>`` and ``saturation/<role>``: the share of the head's ELU inputs (heads.activation_inputs)
  below SATURATION_Z over this update's minibatch forwards, per hidden layer and over all of them (z < -3: the ELU slope
  e^z below 0.05, the definition of logs/analysis/bignet_plateau_20261220/scripts/acts_probe.py);
- ``grad_norm/<role>_layer_max`` / ``_layer_mean``: per Linear weight of the head (the output layer included) the
  gradient's Frobenius norm at each optimizer step - after the ranks' mean and the norm clip - averaged over the steps,
  then the largest and the mean over the layers;
- ``weight_rms/<role>_layer<i>``: the rms entry of each Linear weight of the head after the update (the big net's late
  sensitivity growth is the product of these layers' growth, bignet_plateau REPORT section 5.4);
- ``lstm_gate_low/<role>_input`` / ``_forget`` / ``_output`` (12-20): per recurrent role the share of its LSTM's input,
  forget and output gate elements below 0.05 (sigmoid(z) < 0.05, the definition of
  logs/analysis/bignet_plateau_20261220/scripts/lstm_probe.py) over the valid steps of the update's first sequence forward
  - the first minibatch of the first epoch, the rollout's own parameters on the rollout's data. The pre-activations
  z = W_ih x_t + W_hh h_{t-1} + b come from that forward's own LSTM input, starting memory and output sequence, one
  matrix product per gate after the forward.

Device sums only (a forward hook per ELU input, one foreach norm per optimizer step, one gate count per recurrent role and
update); they ride the KL's reduction and its single host read (FunctionalGraspingPPO._update_policy): no collective and no host read of their own. The KL over the
squared rate (``kl_per_lr2``, the KL-adaptive schedule's sensitivity) comes from the epoch schedule's own host values
(FunctionalGraspingPPO._schedule_epoch)."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional

from .model.heads import activation_inputs

SATURATION_Z = -3.0
ROLES = ("actor", "critic")
# sigmoid(z) < 0.05 as a bound on z: the gates' saturation threshold (lstm_probe.py), compared without the sigmoid.
GATE_LOW = 0.05
GATE_LOW_Z = math.log(GATE_LOW / (1.0 - GATE_LOW))
# nn.LSTM's gate blocks (i, f, g, o) that are counted: input, forget, output.
GATES = {"input": 0, "forget": 1, "output": 3}


class UpdateDiagnostics:
    """The heads' diagnostics of one PPO update: ``begin(optimizer, returns, values)`` before the update's epochs,
    ``end()`` after them, ``extras()`` the device tensor that rides the KL's reduction (averaged over the ranks),
    ``metrics(values)`` the logged values from its host copy."""

    def __init__(self, models: dict[str, nn.Module], device) -> None:
        self.device = torch.device(device)
        self.inputs = {role: activation_inputs(models[role].mlp) for role in ROLES}
        self.weights = {role: [module.weight for module in models[role].mlp.modules() if isinstance(module, nn.Linear)]
                        for role in ROLES}
        self.activation_count = sum(len(found) for found in self.inputs.values())
        self.weight_count = sum(len(found) for found in self.weights.values())
        # sqrt(numel) of each weight, for the rms entries (built once, outside the update).
        self._root_sizes = torch.tensor([weight.numel() for role in ROLES for weight in self.weights[role]],
                                        dtype=torch.float64, device=self.device).sqrt()
        self.models = models
        # The recurrent roles (a fixed set of the configuration: the same layout on every rank).
        self.lstms = {role: models[role].lstm for role in ROLES
                      if isinstance(getattr(models[role], "lstm", None), nn.LSTM)}
        self._handles = []

    def begin(self, optimizer, returns: torch.Tensor, values: torch.Tensor) -> None:
        returns, error = returns.detach().double(), (returns - values).detach().double()
        self.samples = returns.numel()
        self.moments = torch.stack((returns.sum(), returns.square().sum(), error.sum(), error.square().sum()))
        self.saturated = torch.zeros(self.activation_count, dtype=torch.float64, device=self.device)
        self.counted = torch.zeros(self.activation_count, dtype=torch.float64, device=self.device)
        self.gradients = torch.zeros(self.weight_count, dtype=torch.float64, device=self.device)
        self.gates_low = torch.zeros(len(self.lstms) * len(GATES), dtype=torch.float64, device=self.device)
        self.gates_counted = torch.zeros(len(self.lstms), dtype=torch.float64, device=self.device)
        self.steps = 0
        self._gate_pending, self._gate_masks = set(self.lstms), {}
        modules = [module for role in ROLES for module in self.inputs[role]]
        self._handles = [module.register_forward_hook(self._activation_hook(index)) for index, module in enumerate(modules)]
        self._handles.append(optimizer.register_step_pre_hook(self._gradient_hook))
        for index, (role, lstm) in enumerate(self.lstms.items()):
            self._handles.append(self.models[role].register_forward_pre_hook(self._masks_hook(role), with_kwargs=True))
            self._handles.append(lstm.register_forward_hook(self._gate_hook(role, index)))

    def end(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _activation_hook(self, index: int):
        def hook(module, args, output):
            self.saturated[index] += (output.detach() < SATURATION_Z).sum()
            self.counted[index] += output.numel()
        return hook

    def _masks_hook(self, role: str):
        """The role's sequence masks (steps, trajectories) of a PPO minibatch forward, for its LSTM's gate count."""
        def hook(module, args, kwargs):
            if role in self._gate_pending:
                self._gate_masks[role] = kwargs.get("masks", args[1] if len(args) > 1 else None)
        return hook

    def _gate_hook(self, role: str, index: int):
        """The input, forget and output gates below GATE_LOW over the valid steps of the role's first sequence forward
        in the update: z = W_ih x_t + W_hh h_{t-1} + b with h_{t-1} the starting memory, then the LSTM's own outputs."""
        def hook(module, args, output):
            masks = self._gate_masks.pop(role, None)
            if masks is None or role not in self._gate_pending or tuple(args[0].shape[:2]) != tuple(masks.shape):
                return
            self._gate_pending.discard(role)
            hidden = module.hidden_size
            with torch.no_grad():
                inputs = args[0].detach()
                previous = torch.cat((args[1][0].detach(), output[0].detach()[:-1]))
                bias = module.bias_ih_l0.detach() + module.bias_hh_l0.detach()
                valid = masks.to(torch.bool).unsqueeze(-1)
                for slot, gate in enumerate(GATES.values()):
                    rows = slice(gate * hidden, (gate + 1) * hidden)
                    z = functional.linear(inputs, module.weight_ih_l0.detach()[rows], bias[rows])
                    z += functional.linear(previous, module.weight_hh_l0.detach()[rows])
                    self.gates_low[index * len(GATES) + slot] += ((z < GATE_LOW_Z) & valid).sum()
                self.gates_counted[index] += masks.sum() * hidden
        return hook

    def _gradient_hook(self, optimizer, args, kwargs) -> None:
        grads = [weight.grad if weight.grad is not None else torch.zeros_like(weight)
                 for role in ROLES for weight in self.weights[role]]
        self.gradients += torch.stack(torch._foreach_norm(grads)).double()
        self.steps += 1

    def extras(self) -> torch.Tensor:
        """Moments, saturated counts, ELU input counts, summed gradient norms, the weights' rms entries, the low gate
        counts and the counted gate elements (float64; a rank mean of each keeps every ratio below; the weights are the
        same on every rank)."""
        weights = [weight.detach() for role in ROLES for weight in self.weights[role]]
        rms = torch.stack(torch._foreach_norm(weights)).double() / self._root_sizes
        return torch.cat((self.moments, self.saturated, self.counted, self.gradients, rms, self.gates_low,
                          self.gates_counted))

    def metrics(self, values: list[float]) -> dict[str, float]:
        n = self.activation_count
        moments, saturated = values[:4], values[4:4 + n]
        counts, gradients = values[4 + n:4 + 2 * n], values[4 + 2 * n:4 + 2 * n + self.weight_count]
        mean, square, error, error_square = (value / self.samples for value in moments)
        variance = square - mean * mean
        out = {"explained_variance": 1.0 - (error_square - error * error) / variance if variance > 0.0 else 0.0}
        start = 0
        for role in ROLES:
            layers = len(self.inputs[role])
            sat, seen = saturated[start:start + layers], counts[start:start + layers]
            for layer in range(layers):
                out[f"saturation/{role}_layer{layer}"] = sat[layer] / seen[layer] if seen[layer] else 0.0
            out[f"saturation/{role}"] = sum(sat) / sum(seen) if sum(seen) else 0.0
            start += layers
        rms = values[4 + 2 * n + self.weight_count:4 + 2 * n + 2 * self.weight_count]
        start = 0
        for role in ROLES:
            layers = len(self.weights[role])
            norms = [value / max(self.steps, 1) for value in gradients[start:start + layers]]
            out[f"grad_norm/{role}_layer_max"] = max(norms)
            out[f"grad_norm/{role}_layer_mean"] = sum(norms) / layers
            for layer in range(layers):
                out[f"weight_rms/{role}_layer{layer}"] = rms[start + layer]
            start += layers
        gates = values[4 + 2 * n + 2 * self.weight_count:]
        low, counted = gates[:len(self.lstms) * len(GATES)], gates[len(self.lstms) * len(GATES):]
        for index, role in enumerate(self.lstms):
            for slot, name in enumerate(GATES):
                seen = counted[index]
                out[f"lstm_gate_low/{role}_{name}"] = low[index * len(GATES) + slot] / seen if seen else 0.0
        return out
