"""No em dashes in the repository.

The house style is plain punctuation: a colon, a comma, a period, or "to" for a
range. This test fails on U+2014 in any text file git tracks, so the rule holds
without anyone having to remember it. The escape below spells the character out,
so this file does not trip its own check.
"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EM_DASH = "\u2014"
TEXT_SUFFIXES = {".md", ".py", ".toml", ".yml", ".yaml", ".txt", ".ipynb", ".cfg"}


def tracked_text_files() -> list:
    """Every text file git tracks, or every one on disk outside a git checkout."""
    listed = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    if listed.returncode == 0:
        names = [Path(name) for name in listed.stdout.splitlines()]
        return [ROOT / name for name in names if name.suffix in TEXT_SUFFIXES]
    return [
        path for path in sorted(ROOT.rglob("*"))
        if path.suffix in TEXT_SUFFIXES and not set(path.parts) & {".venv", "site", "data"}
    ]


def test_no_em_dashes() -> None:
    found = []
    for path in tracked_text_files():
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            if EM_DASH in line:
                found.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:140]}")
    assert not found, "em dash found:\n" + "\n".join(found)
