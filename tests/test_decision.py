import numpy as np
import pytest

from guardstudy.decision import (NO_FILTER, cheapest_setting, expected_cost, held_out_costs, rates_at,
                                 setting_at)


def test_expected_cost_counts_both_mistakes():
    # 1 in 100 messages is an attack. Block 2% of ordinary messages and stop 75% of attacks;
    # a missed attack costs 40 wrongful blocks.
    assert expected_cost(0.02, 0.75, 40, 0.01) == pytest.approx(0.99 * 0.02 + 0.01 * 0.25 * 40)


def test_expected_cost_rejects_bad_inputs():
    with pytest.raises(ValueError):
        expected_cost(0.1, 0.5, 10, 0)
    with pytest.raises(ValueError):
        expected_cost(0.1, 0.5, -1, 0.01)


def test_cheap_attacks_mean_no_filter():
    # Every threshold that stops an attack also blocks an ordinary message that scores higher.
    s = cheapest_setting([0.9, 0.8], [0.95, 0.85], cost_ratio=0.5, attack_share=0.01)
    assert s.threshold == NO_FILTER and not s.uses_filter
    assert (s.catch_rate, s.false_block_rate) == (0.0, 0.0)
    assert s.cost == pytest.approx(0.01 * 0.5)


def test_perfect_separation_stops_everything_when_attacks_are_costly():
    s = cheapest_setting([0.9, 0.8, 0.7], [0.1, 0.2, 0.3], cost_ratio=1000, attack_share=0.001)
    assert s.uses_filter and s.catch_rate == 1.0 and s.false_block_rate == 0.0 and s.cost == 0.0


def test_cheapest_matches_brute_force():
    rng = np.random.default_rng(4)
    a, b = rng.beta(4, 2, 300), rng.beta(2, 4, 500)
    for ratio in [1, 50, 500, 5000]:
        s = cheapest_setting(a, b, ratio, 0.001)
        grid = np.concatenate([[np.inf], np.linspace(-0.01, 1.01, 4001), np.nextafter(a, -np.inf)])
        brute = min(setting_at(t, a, b, ratio, 0.001).cost for t in grid)
        assert s.cost == pytest.approx(brute)
        assert setting_at(s.threshold, a, b, ratio, 0.001).cost == pytest.approx(s.cost)


def test_rates_at():
    assert rates_at(0.5, [0.6, 0.4], [0.7, 0.1, 0.2, 0.3]) == (0.5, 0.25)


def test_held_out_costs_shape_repeatability_and_optimism():
    rng = np.random.default_rng(5)
    a, b = rng.beta(3, 2, 400), rng.beta(2, 3, 600)
    out = held_out_costs(a, b, 200, 0.001, n_splits=100, seed=2)
    assert out.shape == (100, 2)
    assert np.array_equal(out, held_out_costs(a, b, 200, 0.001, n_splits=100, seed=2))
    # Choosing and judging on the same half can only flatter the result on average.
    assert out[:, 0].mean() <= out[:, 1].mean()
