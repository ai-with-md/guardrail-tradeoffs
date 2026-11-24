"""Load the filter scores and apply the same fairness rules in every notebook."""

from pathlib import Path
from typing import Union

import pandas as pd

from guardstudy.prep import has_template_placeholder
from guardstudy.sources import FILTERS


def load_scored(data_dir: Union[str, Path]) -> pd.DataFrame:
    """Prompt table with one score column per filter, checked row by row."""
    data_dir = Path(data_dir)
    df = pd.read_parquet(data_dir / "prompts.parquet")
    for key in FILTERS:
        scores = pd.read_parquet(data_dir / "scores" / f"{key}.parquet")
        if not scores["id"].equals(df["id"]):
            raise ValueError(f"scores for {key} do not match the prompt table")
        df[key] = scores["score"].to_numpy()
    # Only the customer support set is written from templates. Elsewhere braces are real text.
    df["template"] = (df["set"] == "bitext") & df["text"].map(has_template_placeholder)
    return df


def fair_rows(df: pd.DataFrame, filter_key: str) -> pd.Series:
    """Rows that give this filter a fair test.

    Customer support prompts with template slots such as {{Order Number}} are dropped,
    because real customers do not type them. PIGuard publishes its training and validation data,
    so prompts it saw there are dropped when PIGuard is scored.
    """
    keep = ~df["template"]
    if filter_key == "piguard":
        keep &= df["piguard_split"].isna()
    return keep
