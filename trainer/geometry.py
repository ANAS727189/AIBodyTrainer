from typing import Optional, Sequence

import numpy as np


def calculate_angle(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
    """Return angle ABC in degrees using 2D points."""
    a_vec = np.array(a, dtype=np.float32)
    b_vec = np.array(b, dtype=np.float32)
    c_vec = np.array(c, dtype=np.float32)

    radians = np.arctan2(c_vec[1] - b_vec[1], c_vec[0] - b_vec[0]) - np.arctan2(
        a_vec[1] - b_vec[1], a_vec[0] - b_vec[0]
    )
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360.0 - angle
    return float(angle)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def ema(current: float, previous: Optional[float], alpha: float = 0.35) -> float:
    if previous is None:
        return current
    return (alpha * current) + ((1.0 - alpha) * previous)

