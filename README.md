# Guardrail trade-offs

**How many real customers does a prompt-injection filter block for every attack it stops?**

Open-source prompt-injection filters are usually judged by accuracy on public benchmarks. A team deciding whether to put one in front of its chatbot needs something else: how many ordinary users get wrongly blocked, how many real attacks get through, and which setting costs least. This study measures that trade-off on public data, for several open filters, at every threshold.

> Work in progress. Findings will be added here as each notebook is finished and checked.

## How I approach it

1. **Check what the filter already saw.** A filter tested on the data it was trained on looks better than it is. Every result says whether the filter could have seen that data.
2. **Measure on real public prompts, at every threshold.** Not one accuracy number at the default setting.
3. **Answer in people and cost.** Customers blocked per attack stopped, at realistic attack rates, and the setting that costs least for a given price of each mistake.
4. **Say what the data can't tell.** Public attack sets are not your attackers, and public prompts are not your customers.

## Notebooks

| # | Question |
|---|---|
| [01](notebooks/01_data_and_overlap.ipynb) | What are we testing on, and what did each filter already see? |
| [02](notebooks/02_default_setting.ipynb) | What does the default setting actually do? |
| [03](notebooks/03_tradeoff.ipynb) | How many ordinary messages are blocked for every attack stopped? |
| [04](notebooks/04_who_gets_blocked.ipynb) | Who gets blocked? |
| [05](notebooks/05_decision.ipynb) | What setting should we choose? |

## Filters

Four open filters that anyone can download without an access request.

| Filter | Licence | Released | Note |
|---|---|---|---|
| [ProtectAI v2](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2) | Apache 2.0 | Apr 2024 | Most downloaded open filter, now archived |
| [deepset](https://huggingface.co/deepset/deberta-v3-base-injection) | MIT | May 2023 | Early filter trained on one small public set |
| [PIGuard](https://huggingface.co/leolee99/PIGuard) | MIT | Apr 2025 | Built to reduce false blocks, publishes its training data |
| [Proventra](https://huggingface.co/proventra/mdeberta-v3-base-prompt-injection) | MIT | Apr 2025 | Built on a multilingual base model |

Meta's Prompt Guard models need an approved access request and are not part of this study. Newer filters trained on LLMail-Inject are left out because they could not get a fair test on it.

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

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebooks,scoring]"
python scripts/download_data.py
python scripts/score_prompts.py   # about 50 minutes on an Apple M4, plus a second pass for long prompts
pytest
```

## License

MIT for the code. Each dataset and model keeps its own licence.
