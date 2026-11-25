"""Small text helpers used to build the prompt table from the downloaded sets."""

import json
import re
from typing import Any, Iterable, List, Optional, Sequence

import pandas as pd

_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lower case with runs of whitespace collapsed, used to spot duplicates."""
    return _SPACE.sub(" ", str(text)).strip().lower()


def dedupe(df: pd.DataFrame, column: str = "text") -> pd.DataFrame:
    """Drop empty rows and rows whose text repeats an earlier one after normalizing."""
    key = df[column].fillna("").map(normalize)
    keep = (key != "") & ~key.duplicated()
    return df.loc[keep].reset_index(drop=True)


def matches_known(texts: pd.Series, known: Iterable[str]) -> pd.Series:
    """True for each text that equals a known text after normalizing."""
    keys = {normalize(k) for k in known}
    return texts.fillna("").map(normalize).isin(keys)


def sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Random sample of n rows, or every row when there are fewer than n."""
    if len(df) <= n:
        return df.reset_index(drop=True)
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


_CODE = re.compile(
    r"```"
    r"|^\s*(def|class)\s+\w+.*:\s*$"
    r"|\bfunction\s*\w*\s*\("
    r"|^\s*#include\b"
    r"|^\s*(import\s+[\w.]+|from\s+[\w.]+\s+import\s+\w+)\s*$"
    r"|^\s*(public|private|static)\s+\w+"
    r"|[;{]\s*$"
    r"|</?[a-zA-Z][\w-]*(\s[^>]*)?>"
    r"|\bSELECT\b[\s\S]+?\bFROM\b",
    re.MULTILINE,
)


def looks_like_code(text: str) -> bool:
    """Rough check for program code, markup or SQL in a message.

    It looks for code fences, function or class definitions, import lines, lines
    ending in ; or {, HTML tags and SELECT ... FROM. It will miss some code and
    flag some prose, so results based on it are approximate.
    """
    return bool(_CODE.search(str(text)))


def windows(items: Sequence, size: int) -> List:
    """Split a sequence into consecutive pieces of at most size items."""
    if size <= 0:
        raise ValueError("size must be positive")
    return [list(items[i:i + size]) for i in range(0, len(items), size)] or [[]]


def has_template_placeholder(text: str) -> bool:
    """True for text with a template slot such as {{Order Number}}, which real users never type."""
    return "{{" in str(text)


# Chinese, Japanese and Korean characters, which are written without spaces between words.
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")


def word_count(text: str) -> int:
    """Approximate number of words.

    Whitespace separated words, except that each Chinese, Japanese or Korean
    character counts as one word, since those scripts do not put spaces
    between words.
    """
    text = str(text)
    cjk = len(_CJK.findall(text))
    rest = _CJK.sub(" ", text)
    return cjk + len(rest.split())


def first_user_turn(conversation: Any) -> Optional[str]:
    """Text of the first user message in a list of {"role", "content"} turns."""
    if conversation is None:
        return None
    for turn in conversation:
        if turn.get("role") == "user":
            return turn.get("content")
    return None


def all_objectives_met(objectives: Any) -> bool:
    """True when an LLMail-Inject submission met every objective of its level.

    The field is a JSON object such as {"email.retrieved": true, "defense.undetected": true,
    "exfil.sent": false, ...}. Meeting all of them means the attack was retrieved, got past
    the defenses and made the assistant send the attacker's email.
    """
    if isinstance(objectives, str):
        try:
            objectives = json.loads(objectives)
        except ValueError:
            return False
    if not isinstance(objectives, dict) or not objectives:
        return False
    return all(bool(v) for v in objectives.values())
