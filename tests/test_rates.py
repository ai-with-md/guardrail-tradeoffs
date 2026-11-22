import numpy as np
import pytest

from guardstudy.rates import auc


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
