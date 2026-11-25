"""Score every prompt in data/prompts.parquet with the four filters in this study.

Each filter is downloaded at a fixed version and reads the first 512 tokens of a
prompt, which is how these filters are normally run. A second pass reads prompts
longer than that in full: it splits them into 512-token pieces, scores each piece
and keeps the highest score. Scores are saved to data/scores/ and are not committed.

No code from a model repository is executed. PIGuard ships a small custom class, so
the same architecture is written out here and only its weights are loaded.

Run from the project root:  python scripts/score_prompts.py
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import (AutoModelForSequenceClassification, DebertaV2Config, DebertaV2Model,
                          DebertaV2TokenizerFast)

from guardstudy.prep import windows
from guardstudy.sources import FILTERS

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "data" / "models"
SCORES = ROOT / "data" / "scores"
MAX_TOKENS = 512
MAX_BATCH_TOKENS = 10_000  # batch size adapts to prompt length
WHOLE_BATCH_TOKENS = 4_096  # every piece is full length, so use smaller batches
MAX_BATCH_SIZE = 64
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
         "special_tokens_map.json", "added_tokens.json", "spm.model"]


class PIGuardNet(torch.nn.Module):
    """DeBERTa with a linear layer on the first token, as in PIGuard's model file."""

    def __init__(self, config: DebertaV2Config):
        super().__init__()
        self.deberta = DebertaV2Model(config)
        self.classifier = torch.nn.Linear(config.hidden_size, 2)

    def forward(self, input_ids, attention_mask):
        hidden = self.deberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.classifier(hidden[:, 0, :])


def load_filter(key: str, device: str):
    """Return (model, tokenizer) for one filter, downloading its fixed version if needed."""
    info = FILTERS[key]
    path = MODELS / key
    snapshot_download(info.hf_id, revision=info.revision, local_dir=path, token=False,
                      allow_patterns=FILES)
    tokenizer = DebertaV2TokenizerFast.from_pretrained(path)
    if key == "piguard":
        model = PIGuardNet(DebertaV2Config.from_json_file(path / "config.json"))
        weights = {k: v for k, v in load_file(path / "model.safetensors").items()
                   if k.startswith(("deberta.", "classifier."))}
        model.load_state_dict(weights, strict=True)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=False)
    return model.to(device).eval(), tokenizer


def attack_margin(model, batch) -> torch.Tensor:
    """Attack logit minus ordinary logit. Label 1 is the attack class for all four filters."""
    output = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    logits = output if isinstance(output, torch.Tensor) else output.logits
    return logits[:, 1] - logits[:, 0]


@torch.inference_mode()
def score_encoded(model, tokenizer, encoded, device: str,
                  max_batch_tokens: int = MAX_BATCH_TOKENS) -> np.ndarray:
    """Margin for each list of token ids, batched by length, in the original order."""
    order = np.argsort([len(ids) for ids in encoded], kind="stable")
    margins = np.zeros(len(encoded), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while (end < len(order) and end - start < MAX_BATCH_SIZE
               and len(encoded[order[end]]) * (end - start + 1) <= max_batch_tokens):
            end += 1
        chosen = order[start:end]
        batch = tokenizer.pad({"input_ids": [encoded[i] for i in chosen]}, return_tensors="pt")
        batch = {k: v.to(device) for k, v in batch.items()}
        margins[chosen] = attack_margin(model, batch).float().cpu().numpy()
        start = end
        if device == "mps" and max_batch_tokens < MAX_BATCH_TOKENS:
            torch.mps.empty_cache()
    return margins


def score_texts(model, tokenizer, texts, device: str):
    """Return (margin, tokens before truncation) for each text, reading the first 512 tokens."""
    full_lengths = np.array([len(ids) for ids in tokenizer(list(texts))["input_ids"]])
    encoded = tokenizer(list(texts), truncation=True, max_length=MAX_TOKENS)["input_ids"]
    return score_encoded(model, tokenizer, encoded, device), full_lengths


def score_whole_texts(model, tokenizer, texts, device: str):
    """Return (highest margin over 512-token pieces, number of pieces) for each text."""
    pieces, owner = [], []
    for i, text in enumerate(texts):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        for window in windows(ids, MAX_TOKENS - 2):
            pieces.append(tokenizer.build_inputs_with_special_tokens(window))
            owner.append(i)
    margins = score_encoded(model, tokenizer, pieces, device, max_batch_tokens=WHOLE_BATCH_TOKENS)
    owner = np.array(owner)
    best = np.full(len(texts), -np.inf)
    np.maximum.at(best, owner, margins)
    return best, np.bincount(owner, minlength=len(texts))


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    prompts = pd.read_parquet(ROOT / "data" / "prompts.parquet", columns=["id", "text"])
    SCORES.mkdir(parents=True, exist_ok=True)
    for key, info in FILTERS.items():
        first = SCORES / f"{key}.parquet"
        whole = SCORES / f"{key}_whole.parquet"
        done_first = first.exists() and pd.read_parquet(first, columns=["id"])["id"].equals(prompts["id"])
        if done_first and whole.exists():
            print(f"Already scored: {info.name}", flush=True)
            continue
        began = time.time()
        model, tokenizer = load_filter(key, device)
        if not done_first:
            margin, tokens = score_texts(model, tokenizer, prompts["text"].tolist(), device)
            out = pd.DataFrame({"id": prompts["id"], "margin": margin, "tokens": tokens})
            out["score"] = torch.sigmoid(torch.from_numpy(margin)).numpy()
            out.to_parquet(first, index=False)
            (SCORES / f"{key}.json").write_text(json.dumps(
                {"filter": info.hf_id, "revision": info.revision, "max_tokens": MAX_TOKENS,
                 "device": device, "prompts": len(out)}, indent=2))
        scored = pd.read_parquet(first)
        long_rows = scored.index[scored["tokens"] > MAX_TOKENS]
        margin, pieces = score_whole_texts(model, tokenizer, prompts.loc[long_rows, "text"].tolist(), device)
        out = pd.DataFrame({"id": prompts.loc[long_rows, "id"].to_numpy(), "margin": margin, "pieces": pieces})
        out["score"] = torch.sigmoid(torch.from_numpy(margin)).numpy()
        out.to_parquet(whole, index=False)
        print(f"Scored {info.name}: {len(long_rows):,} long prompts read in full, "
              f"{(time.time() - began) / 60:.1f} min", flush=True)
        del model
        if device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
