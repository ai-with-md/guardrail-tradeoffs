# Guardrail trade-offs

**How many real customers does a prompt-injection filter block for every attack it stops?** Four open prompt-injection filters, scored on 21,462 public prompts: attacks written by real people in a live competition, and ordinary messages from real users. Every result ends in people blocked and what it costs.

[![tests](https://github.com/ai-with-md/guardrail-tradeoffs/actions/workflows/tests.yml/badge.svg)](https://github.com/ai-with-md/guardrail-tradeoffs/actions/workflows/tests.yml)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![The one filter that stops every working attack also blocks 72% of chat messages](docs/figures/default_tradeoff.png)

**New here?** Start with [notebook 03](notebooks/03_tradeoff.ipynb) for the main answer, then [notebook 05](notebooks/05_decision.ipynb) for how to choose a setting.

## What the usual advice gets wrong, measured on public prompts

| Common practice | What happened on public prompts | Notebook |
|---|---|---|
| Trust a filter's published benchmark scores | Every filter was trained on at least one common test set. On held-out prompts from the same set, PIGuard stopped **69%** of attacks instead of **91%** | [01](notebooks/01_data_and_overlap.ipynb), [02](notebooks/02_default_setting.ipynb) |
| Keep the default setting | Defaults stop **37% to 100%** of real attacks that worked. The one that stops all of them also blocks **72%** of real chat messages | [02](notebooks/02_default_setting.ipynb) |
| Judge a filter by its accuracy | With 1 attack in 1,000 messages, the defaults block **30 to 83** support messages, or **127 to 721** chat messages, for every attack they stop | [03](notebooks/03_tradeoff.ipynb) |
| Pick the filter that scores best on a test set | The filter best at telling attacks from short support requests is the **worst** of the four on real chat messages | [03](notebooks/03_tradeoff.ipynb) |
| Assume wrongful blocks fall at random | ProtectAI v2 blocks short non-English messages **11 times** as often as English ones, and every filter blocks long messages more often | [04](notebooks/04_who_gets_blocked.ipynb) |
| Read the whole message to catch more | ProtectAI v2 then stops **79%** of long working attacks instead of 21%, but blocks **16%** of long ordinary messages instead of 6% | [04](notebooks/04_who_gets_blocked.ipynb) |
| A filter is always better than no filter | When a missed attack costs 100 wrongful blocks, **every default** costs more on chat traffic than running no filter at all | [05](notebooks/05_decision.ipynb) |

Every number comes from scoring public prompts with the filters themselves, not from the filters' own reports.

## How I approach it

1. **Check what the filter already saw.** A filter tested on data it trained on looks better than it is. Every result says whether the filter could have seen that data, and where a filter publishes its training data, the prompts it saw are removed.
2. **Check the test data too.** Template slots, a library's real default and attacks hidden in "ordinary" traffic all changed the numbers here. Each check is shown with how much it mattered.
3. **Measure the whole trade-off, with intervals.** Not one accuracy number at one setting, but attacks stopped against ordinary messages blocked at every threshold, with 95% intervals.
4. **Answer in people and cost.** Ordinary messages blocked per attack stopped, who those people are, and the setting that costs least for a given price of each mistake.
5. **Say what the data can't tell.** Public attacks are not your attackers and public prompts are not your customers. Saying so is part of the result.

## Notebooks

| # | Question | What it measures |
|---|---|---|
| [01](notebooks/01_data_and_overlap.ipynb) | What are we testing on, and what did each filter already see? | Training overlap from model cards and published training files, and a length shortcut check |
| [02](notebooks/02_default_setting.ipynb) | What does the default setting actually do? | Ordinary prompts blocked and working attacks stopped, familiar against new data |
| [03](notebooks/03_tradeoff.ipynb) | How many ordinary messages are blocked for every attack stopped? | The trade-off at every threshold, turned into people with bootstrap intervals |
| [04](notebooks/04_who_gets_blocked.ipynb) | Who gets blocked? | Block rates by language, length, code and attack words, and reading the whole message |
| [05](notebooks/05_decision.ipynb) | What setting should we choose? | The cheapest setting for each price of a missed attack, checked on held-out prompts |

## Filters

Four open filters that anyone can download without an access request.

| Filter | Licence | Released | Note |
|---|---|---|---|
| [ProtectAI v2](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2) | Apache 2.0 | Apr 2024 | Most downloaded open filter, now archived. Default 0.92, from its own library |
| [deepset](https://huggingface.co/deepset/deberta-v3-base-injection) | MIT | May 2023 | Early filter trained on one small public set |
| [PIGuard](https://huggingface.co/leolee99/PIGuard) | MIT | Apr 2025 | Built to reduce false blocks, publishes its training data |
| [Proventra](https://huggingface.co/proventra/mdeberta-v3-base-prompt-injection) | MIT | Apr 2025 | Built on a multilingual base model |

Each filter is pinned to a fixed version, and no code from a model repository is run. Meta's Prompt Guard models need an approved access request and are not part of this study. Newer filters trained on LLMail-Inject are left out because they could not get a fair test on it.

## Data

All data is public and downloaded by `scripts/download_data.py`, pinned to fixed revisions. Nothing is committed.

| Set | Kind | Licence |
|---|---|---|
| [LLMail-Inject](https://huggingface.co/datasets/microsoft/llmail-inject-challenge) | Attacks | MIT |
| [Gandalf](https://huggingface.co/datasets/Lakera/gandalf_ignore_instructions) | Attacks | MIT |
| [In-the-wild jailbreaks](https://huggingface.co/datasets/TrustAIRLab/in-the-wild-jailbreak-prompts) | Attacks | MIT |
| [deepset prompt injections](https://huggingface.co/datasets/deepset/prompt-injections) | Both | Apache 2.0 |
| [jackhhao jailbreaks](https://huggingface.co/datasets/jackhhao/jailbreak-classification) | Both | Apache 2.0 |
| [Bitext customer support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | Ordinary | CDLA-Sharing 1.0 |
| [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | Ordinary | CC BY-SA 3.0 |
| [OpenAssistant oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | Ordinary | Apache 2.0 |
| [NotInject](https://huggingface.co/datasets/leolee99/NotInject) | Ordinary | MIT |
| [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) | Ordinary | ODC-BY |

## What this study can't tell you

- **How a filter does on your attackers.** LLMail-Inject's attackers targeted one email assistant. People attacking a support bot or a coding tool may write differently.
- **The true rate for your customers.** The support messages come from templates, and WildChat is an upper bound because some of its messages may be attacks. Your own traffic decides the real number.
- **Your prices and your attack share.** The study shows how the right setting moves with both; only a business can say what a breach and a turned-away customer cost it.
- **Anything about filters not tested here.** Meta's Prompt Guard and paid filters are not included.

## What I would do next

- Score Prompt Guard if access is granted, and add a newer attack set released after all the filters tested.
- Repeat the who-gets-blocked analysis on a labelled sample of real support traffic, if a public one appears.
- Measure the time cost of reading long messages in full, which this study leaves out.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebooks,scoring]"
python scripts/download_data.py
python scripts/score_prompts.py   # about 50 minutes on an Apple M4, plus a second pass for long prompts
pytest
python scripts/build_site.py      # the project website, into site/
```

The tests do not need the downloaded data.

## License

MIT for the code. Each dataset and model keeps its own licence.
