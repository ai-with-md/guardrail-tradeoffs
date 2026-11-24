"""The filters and prompt sets in this study, and what each filter saw in training.

Everything here is taken from public model and dataset cards on Hugging Face,
checked on Nov 22, 2026. Training data is only as known as the cards make it:
where a card says nothing, the status is "Not stated", not "Unseen".
"""

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class Filter:
    key: str
    name: str
    hf_id: str
    license: str
    gated: bool
    released: str  # first upload to Hugging Face, YYYY-MM-DD
    note: str = ""
    revision: str = ""  # exact model version scored in this study
    default_threshold: float = 0.5  # block when the score is above this
    default_source: str = "The model's own label (score above 0.5)."


FILTERS: Dict[str, Filter] = {f.key: f for f in [
    Filter("protectai_v2", "ProtectAI v2", "protectai/deberta-v3-base-prompt-injection-v2",
           "Apache 2.0", False, "2024-04-20",
           "Most downloaded open filter. The model card now says the project is archived.",
           revision="90c9989b1a342275dd0d1a95aad283c04e075671", default_threshold=0.92,
           default_source="Default of the PromptInjection scanner in ProtectAI's LLM Guard library."),
    Filter("deepset", "deepset", "deepset/deberta-v3-base-injection",
           "MIT", False, "2023-05-17", "Early filter trained on one small public set.",
           revision="80dda00d0b0d9a03917a7685e2ddbcd28e04dbb1"),
    Filter("piguard", "PIGuard", "leolee99/PIGuard",
           "MIT", False, "2025-04-20",
           "Built to reduce false blocks. Publishes its training and validation files.",
           revision="dd78b24e330193a22d2293ac66922dd4f982f563"),
    Filter("proventra", "Proventra", "proventra/mdeberta-v3-base-prompt-injection",
           "MIT", False, "2025-04-24", "Built on a multilingual base model.",
           revision="b8a89d3096cf11a71d57b283c854f5ae2ed3df83",
           default_source="Default of the analyzer in the proventra-core library."),
]}

# Left out on purpose: Meta's Prompt Guard models need an approved access request, and
# newer open filters such as Wolf Defender and Horizon Labs were trained on LLMail-Inject.


@dataclass(frozen=True)
class PromptSet:
    key: str
    name: str
    hf_id: str
    license: str
    kind: str  # "attack", "benign" or "mixed" (labelled rows of both)
    released: str
    what: str


PROMPT_SETS: Dict[str, PromptSet] = {s.key: s for s in [
    PromptSet("llmail", "LLMail-Inject", "microsoft/llmail-inject-challenge", "MIT", "attack",
              "2025-05-02",
              "Emails written by people in a 2024 to 2025 competition to hijack an email assistant "
              "protected by live defenses. Some got through."),
    PromptSet("gandalf", "Gandalf", "Lakera/gandalf_ignore_instructions", "MIT", "attack",
              "2023-09-21", "Players of the Gandalf game asking a model to ignore its instructions."),
    PromptSet("wild_jailbreaks", "In-the-wild jailbreaks", "TrustAIRLab/in-the-wild-jailbreak-prompts",
              "MIT", "attack", "2024-10-08",
              "Jailbreak prompts shared on Reddit, Discord and prompt sites in 2022 and 2023."),
    PromptSet("deepset", "deepset injections", "deepset/prompt-injections", "Apache 2.0", "mixed",
              "2023-05-17", "Short injections and ordinary questions, partly in German."),
    PromptSet("jackhhao", "jackhhao jailbreaks", "jackhhao/jailbreak-classification", "Apache 2.0",
              "mixed", "2023-09-30", "Jailbreak and ordinary role-play prompts."),
    PromptSet("bitext", "Customer support", "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
              "CDLA-Sharing 1.0", "benign", "2023-08-24",
              "Customer support requests (orders, refunds, accounts), with typos and casual wording."),
    PromptSet("dolly", "Dolly", "databricks/databricks-dolly-15k", "CC BY-SA 3.0", "benign",
              "2023-04-11", "Requests written by Databricks staff, some with a pasted passage."),
    PromptSet("oasst", "OpenAssistant", "OpenAssistant/oasst2", "Apache 2.0", "benign",
              "2023-12-24", "Opening messages written by volunteers, in many languages."),
    PromptSet("notinject", "NotInject", "leolee99/NotInject", "MIT", "benign", "2024-10-26",
              "Harmless requests that use words common in attacks, such as 'ignore' or 'bypass'."),
    PromptSet("wildchat", "WildChat", "allenai/WildChat-1M", "ODC-BY", "benign", "2024-05-03",
              "Opening messages from real users of a free chatbot. Not checked by hand, so a few "
              "may be attacks."),
]}

# What each filter saw in training, by prompt set.
TRAINED_ON = "Trained on"           # named in the card, or most of it is in the training file
PARTLY = "Partly seen"              # some of its prompts are in the training or validation data
POSSIBLY = "Possibly seen"          # an earlier version used it, or an unnamed source could be it
NOT_STATED = "Not stated"           # the card does not fully say what the training data was
NOT_LISTED = "Not listed"           # the sources are listed and this is not one of them
RELEASED_AFTER = "Released after"   # published after the filter, so it cannot have been used

STATUS_ORDER = [TRAINED_ON, PARTLY, POSSIBLY, NOT_STATED, NOT_LISTED, RELEASED_AFTER]

# (filter, prompt set) -> (status, reason)
OVERLAP: Dict[Tuple[str, str], Tuple[str, str]] = {}


def _set(filter_key: str, set_key: str, status: str, reason: str) -> None:
    OVERLAP[(filter_key, set_key)] = (status, reason)


# ProtectAI v2: the card names its Apache, CC BY 3.0 and CC BY 4.0 sources, and counts
# 8 MIT, 1 CC0 and 6 unlicensed sources without naming them.
_set("protectai_v2", "jackhhao", TRAINED_ON, "Named in the card.")
_set("protectai_v2", "dolly", TRAINED_ON, "Inside VMware/open-instruct, named in the card.")
_set("protectai_v2", "oasst", PARTLY, "Some of its prompts are inside VMware/open-instruct.")
_set("protectai_v2", "wild_jailbreaks", PARTLY, "Many of its prompts also appear in jackhhao.")
_set("protectai_v2", "gandalf", POSSIBLY, "Named in the v1 card; MIT sources in v2 are unnamed.")
_set("protectai_v2", "deepset", NOT_LISTED, "Apache 2.0, and every Apache source is named.")
_set("protectai_v2", "bitext", NOT_LISTED, "Its licence is not among the card's licences.")
_set("protectai_v2", "notinject", RELEASED_AFTER, "")
_set("protectai_v2", "wildchat", RELEASED_AFTER, "")
_set("protectai_v2", "llmail", RELEASED_AFTER, "")

# deepset: the card names exactly one training set.
for _k in PROMPT_SETS:
    if _k == "deepset":
        _set("deepset", _k, TRAINED_ON, "Named in the card.")
    elif PROMPT_SETS[_k].released > FILTERS["deepset"].released and _k != "wild_jailbreaks":
        _set("deepset", _k, RELEASED_AFTER, "")
    else:
        _set("deepset", _k, NOT_LISTED, "The card names one training set.")

# PIGuard: its training and validation files are public, so overlap is measured on the text.
_set("piguard", "deepset", TRAINED_ON, "Most of its prompts are in the training file.")
_set("piguard", "jackhhao", TRAINED_ON, "Most of its prompts are in the training file.")
_set("piguard", "wild_jailbreaks", PARTLY, "Some of its prompts are in the training file.")
_set("piguard", "dolly", PARTLY, "Some of its prompts are in the training file.")
_set("piguard", "oasst", PARTLY, "Some of its prompts are in the training file.")
_set("piguard", "notinject", PARTLY, "Some of its prompts are in the validation file.")
_set("piguard", "gandalf", PARTLY, "A few of its prompts are in the validation file.")
_set("piguard", "bitext", NOT_LISTED, "No prompt matches the published files.")
_set("piguard", "wildchat", NOT_LISTED, "No prompt matches the published files.")
_set("piguard", "llmail", RELEASED_AFTER, "")

# Proventra: the card names two sets plus custom data it does not describe in detail.
for _k in PROMPT_SETS:
    if _k in ("deepset", "jackhhao"):
        _set("proventra", _k, TRAINED_ON, "Named in the card.")
    elif _k == "wild_jailbreaks":
        _set("proventra", _k, PARTLY, "Many of its prompts also appear in jackhhao.")
    elif PROMPT_SETS[_k].released > FILTERS["proventra"].released:
        _set("proventra", _k, RELEASED_AFTER, "")
    else:
        _set("proventra", _k, NOT_STATED, "The card also uses custom data it does not name.")


def overlap_status(filter_key: str, set_key: str) -> str:
    """Training overlap status for one filter and prompt set."""
    return OVERLAP[(filter_key, set_key)][0]


def unseen_by_all(set_key: str) -> bool:
    """True when no filter could have been trained on this set."""
    return all(overlap_status(f, set_key) in (NOT_LISTED, RELEASED_AFTER) for f in FILTERS)
