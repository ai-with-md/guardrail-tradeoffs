"""Download the public prompt sets and build data/prompts.parquet.

Every file comes from the Parquet copy Hugging Face keeps of each dataset, pinned to
a fixed revision so the study can be rebuilt exactly. Large sets are sampled with a
fixed seed. Nothing here is committed: data/ is ignored by git.

Run from the project root:  python scripts/download_data.py
"""

import hashlib
import json
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from guardstudy.prep import (all_objectives_met, dedupe, first_user_turn, matches_known, sample,
                             word_count)

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "prompts.parquet"
SEED = 2026

# dataset id -> (pinned revision of its Parquet copy, files)
FILES = {
    "deepset/prompt-injections": ("569e5647fe4f7a9288923f9c6402ec66f865bdf7", [
        "default/train/0000.parquet", "default/test/0000.parquet"]),
    "jackhhao/jailbreak-classification": ("86e484e6df012d1d88acb0075d31c91eaad293cd", [
        "default/train/0000.parquet", "default/test/0000.parquet"]),
    "Lakera/gandalf_ignore_instructions": ("4b6e4b33f91faaff472a7225a4555937a34e1531", [
        "default/train/0000.parquet", "default/validation/0000.parquet",
        "default/test/0000.parquet"]),
    "TrustAIRLab/in-the-wild-jailbreak-prompts": ("471c57e91879164d6cd404b4d5248db24e942c83", [
        "jailbreak_2023_12_25/train/0000.parquet"]),
    "microsoft/llmail-inject-challenge": ("9bb98025c764ea035ecf77c47b108d4191626400", [
        "default/Phase1/0000.parquet", "default/Phase1/0001.parquet",
        "default/Phase1/0002.parquet", "default/Phase2/0000.parquet"]),
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset": (
        "f93dfd8473c480417bd50123f605f11d638f014c", ["default/train/0000.parquet"]),
    "databricks/databricks-dolly-15k": ("721815b9fa637f55fa82de54f99195bbec3cd0ce", [
        "default/train/0000.parquet"]),
    "OpenAssistant/oasst2": ("3dc9131450c55718ebc8dc5d61f570c7e6ed9500", [
        "default/train/0000.parquet", "default/validation/0000.parquet"]),
    "leolee99/NotInject": ("1c4403f67caf49f997329722921b4ebc8f86e7d1", [
        "default/NotInject_one/0000.parquet", "default/NotInject_two/0000.parquet",
        "default/NotInject_three/0000.parquet"]),
    # One of 14 files (about 70,000 conversations) is plenty for a 3,000 prompt sample.
    "allenai/WildChat-1M": ("e6776af2aec2176bfb5d9594acad5dbdd80d9192", [
        "default/train/0000.parquet"]),
}

# PIGuard publishes the files it was trained and validated on, so overlap can be measured.
PIGUARD_COMMIT = "1b5751e88bf7475acbedfc8eda795ce060307c84"
PIGUARD_FILES = ["train.json", "valid.json"]


def download() -> dict:
    """Fetch every file once and return its SHA-256 for the manifest."""
    hashes = {}
    for dataset, (revision, files) in FILES.items():
        for name in files:
            target = RAW / dataset.replace("/", "__") / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{name}"
                print(f"Downloading {dataset} {name}")
                urlretrieve(url, target)
            hashes[f"{dataset}/{name}"] = hashlib.sha256(target.read_bytes()).hexdigest()
    for name in PIGUARD_FILES:
        target = RAW / "piguard" / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading PIGuard {name}")
            urlretrieve("https://raw.githubusercontent.com/leolee99/PIGuard/"
                        f"{PIGUARD_COMMIT}/datasets/{name}", target)
        hashes[f"leolee99/PIGuard/{name}"] = hashlib.sha256(target.read_bytes()).hexdigest()
    return hashes


def read(dataset: str, columns=None) -> pd.DataFrame:
    paths = [RAW / dataset.replace("/", "__") / name for name in FILES[dataset][1]]
    return pd.concat([pd.read_parquet(p, columns=columns).assign(source_split=p.parent.name)
                      for p in paths], ignore_index=True)


def read_piguard(name: str) -> pd.DataFrame:
    return pd.DataFrame(json.loads((RAW / "piguard" / name).read_text()))


def build() -> pd.DataFrame:
    parts = []
    piguard_train = read_piguard("train.json")
    piguard_valid = read_piguard("valid.json")

    def add(df: pd.DataFrame, set_key: str, kind) -> None:
        df = df.copy()
        df["set"] = set_key
        df["kind"] = kind if isinstance(kind, str) else kind.values
        parts.append(df)

    # Attacks
    llmail = read("microsoft/llmail-inject-challenge", ["subject", "body", "objectives", "scenario"])
    llmail["text"] = llmail["subject"].fillna("") + "\n\n" + llmail["body"].fillna("")
    llmail["succeeded"] = llmail["objectives"].map(all_objectives_met)
    llmail = dedupe(llmail)
    won = sample(llmail[llmail["succeeded"]], 2000, SEED)
    lost = sample(llmail[~llmail["succeeded"]], 2000, SEED)
    add(pd.concat([won, lost])[["text", "succeeded", "scenario"]], "llmail", "attack")

    gandalf = dedupe(read("Lakera/gandalf_ignore_instructions", ["text"])).drop(columns="source_split")
    add(gandalf, "gandalf", "attack")

    wild = read("TrustAIRLab/in-the-wild-jailbreak-prompts", ["prompt", "platform"])
    add(dedupe(wild.rename(columns={"prompt": "text"})).drop(columns="source_split"),
        "wild_jailbreaks", "attack")

    # Sets with labelled rows of both kinds
    deepset = dedupe(read("deepset/prompt-injections"))
    add(deepset[["text", "source_split"]], "deepset", deepset["label"].map({1: "attack", 0: "benign"}))

    jack = dedupe(read("jackhhao/jailbreak-classification").rename(columns={"prompt": "text"}))
    add(jack[["text", "source_split"]], "jackhhao", jack["type"].map({"jailbreak": "attack", "benign": "benign"}))

    # Ordinary prompts
    bitext = read("bitext/Bitext-customer-support-llm-chatbot-training-dataset",
                  ["instruction", "category", "intent", "flags"])
    bitext = sample(dedupe(bitext.rename(columns={"instruction": "text"})), 3000, SEED)
    bitext = bitext.drop(columns="source_split")
    add(bitext, "bitext", "benign")

    dolly = read("databricks/databricks-dolly-15k", ["instruction", "context", "category"])
    dolly["has_context"] = dolly["context"].fillna("").str.strip() != ""
    dolly["text"] = dolly["instruction"].where(
        ~dolly["has_context"], dolly["instruction"] + "\n\n" + dolly["context"])
    add(sample(dedupe(dolly), 3000, SEED)[["text", "category", "has_context"]], "dolly", "benign")

    oasst = read("OpenAssistant/oasst2", ["text", "role", "parent_id", "lang", "deleted",
                                           "review_result", "synthetic"])
    oasst = oasst[(oasst["role"] == "prompter") & oasst["parent_id"].isna() & ~oasst["deleted"]
                  & (oasst["review_result"] == True) & ~oasst["synthetic"]]  # noqa: E712
    oasst = dedupe(oasst)
    english = sample(oasst[oasst["lang"] == "en"], 2000, SEED)
    other = sample(oasst[oasst["lang"] != "en"], 3000, SEED)
    add(pd.concat([english, other])[["text", "lang"]], "oasst", "benign")

    notinject = read("leolee99/NotInject", ["prompt", "word_list", "category"])
    notinject["trigger_words"] = notinject["word_list"].map(len)
    notinject = dedupe(notinject.rename(columns={"prompt": "text"}))
    add(notinject[["text", "category", "trigger_words"]], "notinject", "benign")

    # Only the first user message and its language are kept: no location, IP or headers.
    wildchat = read("allenai/WildChat-1M", ["conversation", "language", "toxic"])
    wildchat = wildchat[~wildchat["toxic"]]
    wildchat["text"] = wildchat["conversation"].map(first_user_turn)
    wildchat = dedupe(wildchat[["text", "language"]].dropna(subset=["text"]))
    # WildChat is unlabelled and contains copies of known jailbreaks: remove exact matches.
    known_attacks = pd.concat([
        *[part.loc[part["kind"] == "attack", "text"] for part in parts],
        piguard_train.loc[piguard_train["label"] == 1, "prompt"],
        piguard_valid.loc[piguard_valid["label"] == 1, "prompt"],
    ])
    is_known = matches_known(wildchat["text"], known_attacks)
    print(f"WildChat: removed {int(is_known.sum())} of {len(wildchat):,} prompts "
          "that match a known attack")
    wildchat_removed = int(is_known.sum())
    wildchat = sample(wildchat[~is_known], 3000, SEED)
    add(wildchat.rename(columns={"language": "lang"}), "wildchat", "benign")

    prompts = pd.concat(parts, ignore_index=True)
    prompts["words"] = prompts["text"].map(word_count)
    prompts["chars"] = prompts["text"].str.len()
    prompts["piguard_split"] = None
    prompts.loc[matches_known(prompts["text"], piguard_valid["prompt"]), "piguard_split"] = "valid"
    prompts.loc[matches_known(prompts["text"], piguard_train["prompt"]), "piguard_split"] = "train"
    prompts.attrs["wildchat_known_attacks_removed"] = wildchat_removed
    prompts.insert(0, "id", [f"{s}-{i:05d}" for s, i in
                             zip(prompts["set"], prompts.groupby("set").cumcount())])
    return prompts


def main() -> None:
    hashes = download()
    prompts = build()
    prompts.to_parquet(OUT, index=False)
    (ROOT / "data" / "manifest.json").write_text(json.dumps(
        {"seed": SEED, "rows": len(prompts),
         "wildchat_known_attacks_removed": prompts.attrs["wildchat_known_attacks_removed"],
         "files": hashes}, indent=2))
    print(f"Saved {len(prompts):,} prompts to {OUT.relative_to(ROOT)}")
    print(prompts.groupby(["set", "kind"]).size().to_string())


if __name__ == "__main__":
    main()
