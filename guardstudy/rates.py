"""Block rates with intervals, and how well a score separates attacks from ordinary prompts."""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.stats import rankdata

DEFAULT_THRESHOLD = 0.5


def auc(attack_scores, benign_scores) -> float:
    """Chance that a random attack scores higher than a random ordinary prompt.

    Ties count as half. 0.5 means the score carries no information, 1.0 means
    every attack scores above every ordinary prompt.
    """
    a = np.asarray(attack_scores, dtype=float)
    b = np.asarray(benign_scores, dtype=float)
    if len(a) == 0 or len(b) == 0:
        raise ValueError("need at least one attack and one ordinary prompt")
    ranks = rankdata(np.concatenate([a, b]))
    rank_sum = ranks[: len(a)].sum()
    return float((rank_sum - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """95% Wilson interval for a proportion. It stays sensible for rates near 0 or 1."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    p = successes / n
    denominator = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denominator
    low = 0.0 if successes == 0 else float(centre - half)
    high = 1.0 if successes == n else float(centre + half)
    return low, high


@dataclass(frozen=True)
class Rate:
    """Share of prompts blocked, with its 95% interval."""

    blocked: int
    n: int
    rate: float
    low: float
    high: float


def block_rate(scores, threshold: float = DEFAULT_THRESHOLD) -> Rate:
    """Share of scores above the threshold. A filter blocks when its score is above it."""
    values = np.asarray(scores, dtype=float)
    if len(values) == 0:
        raise ValueError("need at least one score")
    if np.isnan(values).any():
        raise ValueError("scores contain missing values")
    blocked = int((values > threshold).sum())
    low, high = wilson_interval(blocked, len(values))
    return Rate(blocked, len(values), blocked / len(values), low, high)
