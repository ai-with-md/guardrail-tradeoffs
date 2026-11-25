import numpy as np
import pytest

from guardstudy.tradeoff import (blocked_per_attack_stopped, bootstrap_false_block_at_catch,
                                 false_block_at_catch, threshold_for_catch_rate)


def test_threshold_stops_at_least_the_requested_share():
    attack = [0.9, 0.8, 0.7, 0.6]
    for rate, stopped in [(0.25, 1), (0.5, 2), (0.6, 3), (1.0, 4)]:
        t = threshold_for_catch_rate(attack, rate)
        assert (np.array(attack) > t).sum() == stopped


def test_threshold_handles_ties():
    t = threshold_for_catch_rate([0.9, 0.9, 0.9, 0.1], 0.5)
    assert (np.array([0.9, 0.9, 0.9, 0.1]) > t).sum() == 3


def test_threshold_rejects_bad_input():
    with pytest.raises(ValueError):
        threshold_for_catch_rate([0.5], 0)
    with pytest.raises(ValueError):
        threshold_for_catch_rate([], 0.5)


def test_false_block_at_catch():
    attack = [0.9, 0.8, 0.7, 0.6]
    benign = [0.1, 0.65, 0.75, 0.2]
    assert false_block_at_catch(attack, benign, 0.5)[0] == 0.0
    assert false_block_at_catch(attack, benign, 0.75)[0] == 0.25
    assert false_block_at_catch(attack, benign, 1.0)[0] == 0.5


def test_blocked_per_attack_stopped_counts_messages():
    # 1,000,000 messages, 1 in 1,000 an attack: 1,000 attacks and 999,000 ordinary.
    # Stop half the attacks (500) and block 1% of ordinary messages (9,990).
    assert blocked_per_attack_stopped(0.01, 0.5, 0.001) == pytest.approx(9990 / 500)


def test_blocked_per_attack_stopped_works_on_arrays_and_rejects_bad_shares():
    out = blocked_per_attack_stopped(np.array([0.01, 0.02]), 0.5, 0.01)
    assert out.shape == (2,) and out[1] == pytest.approx(2 * out[0])
    with pytest.raises(ValueError):
        blocked_per_attack_stopped(0.01, 0.5, 0)
    with pytest.raises(ValueError):
        blocked_per_attack_stopped(0.01, 0, 0.01)


def test_bootstrap_matches_point_estimate_on_average_and_is_repeatable():
    rng = np.random.default_rng(3)
    attack, benign = rng.beta(5, 2, 400), rng.beta(2, 5, 600)
    rates = [0.5, 0.8]
    boots = bootstrap_false_block_at_catch(attack, benign, rates, n_boot=300, seed=1)
    assert boots.shape == (300, 2)
    assert np.array_equal(boots, bootstrap_false_block_at_catch(attack, benign, rates, n_boot=300, seed=1))
    for i, r in enumerate(rates):
        point = false_block_at_catch(attack, benign, r)[0]
        low, high = np.percentile(boots[:, i], [2.5, 97.5])
        assert low <= point <= high


def test_bootstrap_agrees_with_direct_calculation_on_one_resample():
    attack, benign = np.array([0.9, 0.8, 0.7, 0.6]), np.array([0.1, 0.65, 0.75, 0.2])
    rng = np.random.default_rng(0)
    a, o = rng.choice(attack, 4), rng.choice(benign, 4)
    direct = false_block_at_catch(a, o, 0.75)[0]
    assert bootstrap_false_block_at_catch(attack, benign, [0.75], n_boot=1, seed=0)[0, 0] == direct
