"""Physics-rate possession follower shared by tabletop tasks."""
import torch
POSSESSION_FOLLOWER_TIME_S = 0.15

def advance_hold_follower(follower: torch.Tensor, possession: torch.Tensor, physics_dt: float,
                          fall_s: float | torch.Tensor = POSSESSION_FOLLOWER_TIME_S, *,
                          rise_s: float | torch.Tensor = POSSESSION_FOLLOWER_TIME_S) -> torch.Tensor:
    """One physics tick of the hold follower z within [0, 1]: up by dt / ``rise_s`` (0.15 s unless given) while
    possession S2 holds, else down by dt / ``fall_s`` (0.15 s unless given); a tensor time gives each environment its
    own."""
    down = physics_dt / fall_s
    return (follower + torch.where(possession, physics_dt / rise_s, -down)).clamp(0.0, 1.0)
