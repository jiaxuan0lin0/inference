"""The checkpoint's policy as the benchmark runs it (builder B): its contract and actor (checkpoint.py), the actor
observation groups from a perception tier's reading (observations.py), the PC side of the action terms (actions.py), the
lift command's T sources (lift_command.py) and the per-step policy process (policy.py)."""


def load_policy(checkpoint, **kwargs):
    """The RL method's backend for ``checkpoint`` (methods/rl.py DEFAULT_BACKEND; backend.PolicyBackend)."""
    from .backend import PolicyBackend

    return PolicyBackend(checkpoint, **kwargs)

