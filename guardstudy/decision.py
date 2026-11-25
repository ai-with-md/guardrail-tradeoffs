"""Choose a threshold by what each mistake costs.

Costs are measured in units of one wrongly blocked ordinary message. cost_ratio is
how many wrongful blocks one missed attack is worth, and attack_share is the
fraction of incoming messages that are attacks. The expected cost per message of a
threshold is

    (1 - attack_share) * false_block_rate + attack_share * (1 - catch_rate) * cost_ratio

Running no filter at all is always an option: it blocks nothing and misses every attack.
"""

from dataclasses import dataclass

import numpy as np

NO_FILTER = np.inf


def expected_cost(false_block_rate, catch_rate, cost_ratio, attack_share):
    """Expected cost per incoming message, in wrongful-block units."""
    if not 0 < attack_share < 1:
        raise ValueError("attack_share must be between 0 and 1")
    if np.any(np.asarray(cost_ratio) < 0):
        raise ValueError("cost_ratio must not be negative")
    return ((1 - attack_share) * np.asarray(false_block_rate, dtype=float)
            + attack_share * (1 - np.asarray(catch_rate, dtype=float)) * cost_ratio)


@dataclass(frozen=True)
class Setting:
    """A threshold and how it performs on the prompts it was measured on."""

    threshold: float
    catch_rate: float
    false_block_rate: float
    cost: float

    @property
    def uses_filter(self) -> bool:
        return bool(np.isfinite(self.threshold))


def rates_at(threshold, attack_scores, benign_scores):
    """(catch rate, false block rate) when blocking scores above the threshold."""
    a = np.asarray(attack_scores, dtype=float)
    b = np.asarray(benign_scores, dtype=float)
    return float((a > threshold).mean()), float((b > threshold).mean())


def setting_at(threshold, attack_scores, benign_scores, cost_ratio, attack_share) -> Setting:
    catch, false_block = rates_at(threshold, attack_scores, benign_scores)
    return Setting(float(threshold), catch, false_block,
                   float(expected_cost(false_block, catch, cost_ratio, attack_share)))


def cheapest_setting(attack_scores, benign_scores, cost_ratio, attack_share) -> Setting:
    """The threshold with the lowest expected cost, including running no filter.

    Only thresholds just below an attack score can be cheapest, so those are the
    candidates. Ties go to the higher threshold, which blocks less.
    """
    a = np.sort(np.asarray(attack_scores, dtype=float))
    b = np.sort(np.asarray(benign_scores, dtype=float))
    if len(a) == 0 or len(b) == 0:
        raise ValueError("need attack and ordinary scores")
    candidates = np.concatenate([[NO_FILTER], np.nextafter(np.unique(a), -np.inf)[::-1]])
    catch = 1 - np.searchsorted(a, candidates, side="right") / len(a)
    false_block = 1 - np.searchsorted(b, candidates, side="right") / len(b)
    costs = expected_cost(false_block, catch, cost_ratio, attack_share)
    best = int(np.argmin(costs))
    return Setting(float(candidates[best]), float(catch[best]), float(false_block[best]), float(costs[best]))


def held_out_costs(attack_scores, benign_scores, cost_ratio, attack_share,
                   n_splits: int = 200, seed: int = 0) -> np.ndarray:
    """Cost of the cheapest setting when it is chosen on one half and used on the other.

    Each split divides attacks and ordinary prompts in half at random, picks the
    cheapest threshold on the first half, and measures it on the second. Returns an
    array of shape (n_splits, 2): cost on the half used to choose, cost on the
    held-out half. The gap between the two columns is how much choosing and judging
    on the same data flatters the result.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(attack_scores, dtype=float)
    b = np.asarray(benign_scores, dtype=float)
    out = np.empty((n_splits, 2))
    for i in range(n_splits):
        pa, pb = rng.permutation(len(a)), rng.permutation(len(b))
        a1, a2 = a[pa[: len(a) // 2]], a[pa[len(a) // 2:]]
        b1, b2 = b[pb[: len(b) // 2]], b[pb[len(b) // 2:]]
        chosen = cheapest_setting(a1, b1, cost_ratio, attack_share)
        out[i] = chosen.cost, setting_at(chosen.threshold, a2, b2, cost_ratio, attack_share).cost
    return out
