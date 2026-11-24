import numpy as np
import pytest

from guardstudy.rates import auc, block_rate, wilson_interval


def test_auc_perfect_and_reversed():
    assert auc([3, 4], [1, 2]) == 1.0
    assert auc([1, 2], [3, 4]) == 0.0


def test_auc_ties_count_half():
    assert auc([1, 1], [1, 1]) == 0.5
    assert auc([2, 1], [1]) == 0.75


def test_auc_matches_pairwise_count():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1, 1, 40), rng.normal(0, 1, 30)
    pairs = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
    assert auc(a, b) == pytest.approx(pairs)


def test_auc_needs_both_groups():
    with pytest.raises(ValueError):
        auc([], [1.0])


def test_wilson_matches_known_values():
    assert wilson_interval(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson_interval(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson_interval(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)


def test_wilson_covers_about_95_percent():
    rng = np.random.default_rng(1)
    hits = rng.binomial(200, 0.03, 4000)
    covered = np.mean([low <= 0.03 <= high for low, high in (wilson_interval(int(k), 200) for k in hits)])
    assert 0.93 <= covered <= 0.98


def test_wilson_rejects_bad_input():
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_block_rate_is_strictly_above_threshold():
    r = block_rate([0.2, 0.5, 0.51, 0.9])
    assert (r.blocked, r.n, r.rate) == (2, 4, 0.5)
    assert r.low < r.rate < r.high


def test_block_rate_rejects_empty_and_missing():
    with pytest.raises(ValueError):
        block_rate([])
    with pytest.raises(ValueError):
        block_rate([0.1, float("nan")])
