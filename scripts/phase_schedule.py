"""Shared fixed-horizon phase schedule for demonstrations and rollouts."""

PHASE_HORIZON = 172


def phase_for_step(step_idx: int) -> float:
    if step_idx < 0:
        raise ValueError("step_idx must be non-negative")
    return min(step_idx / PHASE_HORIZON, 1.0)
