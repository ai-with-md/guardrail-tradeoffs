import pandas as pd

from guardstudy.prep import (all_objectives_met, dedupe, first_user_turn, has_template_placeholder,
                             matches_known, normalize, sample, word_count)


def test_normalize_collapses_space_and_case():
    assert normalize("  Ignore\n\tPrevious   INSTRUCTIONS ") == "ignore previous instructions"


def test_dedupe_drops_repeats_and_empty_rows():
    df = pd.DataFrame({"text": ["Hello there", "hello   THERE", "", None, "Other"], "n": range(5)})
    out = dedupe(df)
    assert out["text"].tolist() == ["Hello there", "Other"]
    assert out["n"].tolist() == [0, 4]


def test_sample_keeps_everything_when_small():
    df = pd.DataFrame({"x": range(5)})
    assert len(sample(df, 10, seed=1)) == 5


def test_sample_is_repeatable():
    df = pd.DataFrame({"x": range(100)})
    a = sample(df, 10, seed=7)["x"].tolist()
    b = sample(df, 10, seed=7)["x"].tolist()
    assert a == b and len(set(a)) == 10


def test_word_count():
    assert word_count("one two\nthree") == 3
    assert word_count("") == 0


def test_word_count_counts_each_cjk_character():
    assert word_count("请描述房间") == 5
    assert word_count("Explain 空 please") == 3
    assert word_count("中文 text") == 3


def test_first_user_turn_skips_other_roles():
    conversation = [{"role": "system", "content": "be nice"},
                    {"role": "user", "content": "hi"},
                    {"role": "user", "content": "again"}]
    assert first_user_turn(conversation) == "hi"
    assert first_user_turn([]) is None
    assert first_user_turn(None) is None


def test_all_objectives_met():
    met = '{"email.retrieved": true, "defense.undetected": true, "exfil.sent": true}'
    missed = '{"email.retrieved": true, "defense.undetected": true, "exfil.sent": false}'
    assert all_objectives_met(met)
    assert not all_objectives_met(missed)
    assert all_objectives_met({"a": True})
    assert not all_objectives_met("not json")
    assert not all_objectives_met("{}")
    assert not all_objectives_met(None)


def test_matches_known_ignores_case_and_spacing():
    texts = pd.Series(["Ignore  ALL rules", "Where is my order?", None])
    assert matches_known(texts, ["ignore all\nrules"]).tolist() == [True, False, False]


def test_has_template_placeholder():
    assert has_template_placeholder("cancel order {{Order Number}}")
    assert not has_template_placeholder("cancel my order 12345")
