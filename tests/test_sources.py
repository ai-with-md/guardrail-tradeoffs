from guardstudy.sources import (FILTERS, OVERLAP, PROMPT_SETS, RELEASED_AFTER, STATUS_ORDER,
                                TRAINED_ON, overlap_status, unseen_by_all)
from guardstudy.style import FILTER_COLORS, STATUS_COLORS


def test_every_filter_and_set_has_a_status():
    for f in FILTERS:
        for s in PROMPT_SETS:
            assert overlap_status(f, s) in STATUS_ORDER
    assert len(OVERLAP) == len(FILTERS) * len(PROMPT_SETS)


def test_released_after_matches_dates():
    # A set marked "Released after" must really be newer than the filter.
    for (f, s), (status, _) in OVERLAP.items():
        if status == RELEASED_AFTER:
            assert PROMPT_SETS[s].released > FILTERS[f].released, (f, s)


def test_known_training_sets_from_model_cards():
    assert overlap_status("protectai_v2", "jackhhao") == TRAINED_ON
    assert overlap_status("protectai_v2", "dolly") == TRAINED_ON
    assert overlap_status("deepset", "deepset") == TRAINED_ON
    assert overlap_status("piguard", "jackhhao") == TRAINED_ON
    assert overlap_status("proventra", "deepset") == TRAINED_ON


def test_study_uses_only_filters_anyone_can_download():
    assert len(FILTERS) == 4
    assert not any(f.gated for f in FILTERS.values())


def test_llmail_is_the_only_set_no_filter_could_have_seen():
    assert [s for s in PROMPT_SETS if unseen_by_all(s)] == ["llmail"]


def test_every_filter_and_status_has_a_colour():
    assert set(FILTER_COLORS) == set(FILTERS)
    assert set(STATUS_COLORS) == set(STATUS_ORDER)


def test_default_thresholds_come_from_each_filters_own_library():
    assert FILTERS["protectai_v2"].default_threshold == 0.92
    assert all(FILTERS[k].default_threshold == 0.5 for k in ("deepset", "piguard", "proventra"))
