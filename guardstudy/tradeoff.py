"""From rates to people: the trade-off between attacks stopped and ordinary prompts blocked."""

from typing import Sequence, Tuple

import numpy as np


def threshold_for_catch_rate(attack_scores, catch_rate: float) -> float:
    """Highest threshold that still stops at least this share of the attacks.

    A prompt is blocked when its score is above the threshold, as everywhere else in
    the study.
    """
    if not 0 < catch_rate <= 1:
        raise ValueError("catch_rate must be in (0, 1]")
    scores = np.sort(np.asarray(attack_scores, dtype=float))[::-1]
    if len(scores) == 0:
        raise ValueError("need at least one attack score")
    needed = int(np.ceil(catch_rate * len(scores) - 1e-9))
    return float(np.nextafter(scores[needed - 1], -np.inf))


def false_block_at_catch(attack_scores, benign_scores, catch_rate: float) -> Tuple[float, float]:
    """Share of ordinary prompts blocked when the threshold stops this share of attacks.

    Returns (false block rate, threshold).
    """
    threshold = threshold_for_catch_rate(attack_scores, catch_rate)
    benign = np.asarray(benign_scores, dtype=float)
    if len(benign) == 0:
        raise ValueError("need at least one ordinary prompt score")
    return float((benign > threshold).mean()), threshold


def blocked_per_attack_stopped(false_block_rate, catch_rate, attack_share):
    """Ordinary messages blocked for every attack stopped.

    attack_share is the fraction of all incoming messages that are attacks. Of N
    messages, N * attack_share * catch_rate attacks are stopped and
    N * (1 - attack_share) * false_block_rate ordinary messages are blocked.
    """
    false_block_rate = np.asarray(false_block_rate, dtype=float)
    catch_rate = np.asarray(catch_rate, dtype=float)
    attack_share = np.asarray(attack_share, dtype=float)
    if np.any((attack_share <= 0) | (attack_share >= 1)):
        raise ValueError("attack_share must be between 0 and 1")
    if np.any(catch_rate <= 0):
        raise ValueError("catch_rate must be positive")
    result = false_block_rate * (1 - attack_share) / (catch_rate * attack_share)
    return float(result) if result.ndim == 0 else result


def bootstrap_false_block_at_catch(attack_scores, benign_scores, catch_rates: Sequence[float],
                                   n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """False block rate at each catch rate, for n_boot resamples of both groups.

    Returns an array of shape (n_boot, len(catch_rates)). Percentiles across the
    first axis give intervals that reflect sampling noise in attacks and ordinary
    prompts alike.
    """
    rng = np.random.default_rng(seed)
    attack = np.asarray(attack_scores, dtype=float)
    benign = np.asarray(benign_scores, dtype=float)
    rates = np.asarray(catch_rates, dtype=float)
    needed = np.ceil(rates * len(attack) - 1e-9).astype(int)
    out = np.empty((n_boot, len(rates)))
    for b in range(n_boot):
        a = np.sort(rng.choice(attack, len(attack)))[::-1]
        o = np.sort(rng.choice(benign, len(benign)))
        thresholds = np.nextafter(a[needed - 1], -np.inf)
        out[b] = 1 - np.searchsorted(o, thresholds, side="right") / len(o)
    return out
