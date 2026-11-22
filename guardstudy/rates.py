"""How well a score separates attacks from ordinary prompts."""

import numpy as np
from scipy.stats import rankdata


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
