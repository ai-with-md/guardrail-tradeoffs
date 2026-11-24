import pandas as pd
import pytest

from guardstudy.scored import fair_rows, load_scored
from guardstudy.sources import FILTERS


def table():
    return pd.DataFrame({
        "id": ["a", "b", "c"],
        "set": ["bitext", "dolly", "dolly"],
        "text": ["cancel {{Order Number}}", "seen before", "new prompt"],
        "piguard_split": [None, "train", None],
    })


def write_data(tmp_path, ids=None):
    df = table()
    df.to_parquet(tmp_path / "prompts.parquet")
    (tmp_path / "scores").mkdir()
    for key in FILTERS:
        pd.DataFrame({"id": ids or df["id"].tolist(), "score": [0.1, 0.2, 0.3]}).to_parquet(
            tmp_path / "scores" / f"{key}.parquet")


def test_load_scored_adds_scores_and_template_flag(tmp_path):
    write_data(tmp_path)
    df = load_scored(tmp_path)
    assert df["piguard"].tolist() == [0.1, 0.2, 0.3]
    assert df["template"].tolist() == [True, False, False]


def test_load_scored_refuses_misaligned_scores(tmp_path):
    write_data(tmp_path, ids=["c", "b", "a"])
    with pytest.raises(ValueError):
        load_scored(tmp_path)


def test_fair_rows_drop_templates_for_all_and_seen_prompts_for_piguard(tmp_path):
    write_data(tmp_path)
    df = load_scored(tmp_path)
    assert fair_rows(df, "protectai_v2").tolist() == [False, True, True]
    assert fair_rows(df, "piguard").tolist() == [False, False, True]


def test_braces_outside_the_support_set_are_kept(tmp_path):
    df = table().assign(set=["wild_jailbreaks", "dolly", "dolly"])
    df.to_parquet(tmp_path / "prompts.parquet")
    (tmp_path / "scores").mkdir()
    for key in FILTERS:
        pd.DataFrame({"id": df["id"], "score": [0.1, 0.2, 0.3]}).to_parquet(
            tmp_path / "scores" / f"{key}.parquet")
    assert load_scored(tmp_path)["template"].tolist() == [False, False, False]
