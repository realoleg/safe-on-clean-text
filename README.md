# Conformal LLM Screening Reads Silence as Safety

A system reads texts and sends the risky ones to people.
Now the texts arrive cut. Does it ask people for more help?

It asks for less.

## What we found

Four LLMs, set to find 90% of risky texts, on Reddit posts labelled as stress and chatbot messages labelled as toxic:

| | Whole texts | First quarter only |
|---|---|---|
| Risky texts missed, of 100 | about 10 | 44 to 64 |
| Texts sent to people, of 1,000 | 191 to 425 | 74 to 203 |
| Texts people would need to read to find 90% again | | 556 to 818 |

- Three people read cut texts too. Where most of them couldn't tell, the LLMs said "no risk" in **73% to 92%** of cases.
- Telling the LLM that a text may be cut changes little.
- Setting the threshold on texts cut in the same way works, but people then read more than half of everything.

The labels are not diagnoses, and this is not a clinical tool.

## Reproduce the paper

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run silence-as-safety paper --check
```

About 5 minutes on a MacBook Air M2. No GPU, API key or dataset is needed: the model answers are stored here.
Every number, table and figure is rebuilt and compared with `results/paper/`. Without `--check`, the files are written there.

## Run the models again

Not needed for the paper. The local models and the encoders need Apple silicon.

```bash
uv run silence-as-safety prepare               # download the datasets, cut the texts
uv run silence-as-safety llm run --model qwen  # or gemma, gpt, deepseek
uv run silence-as-safety llm export            # answers to predictions, overwrites the stored ones
```

This runs Dreaddit. Add `--config configs/toxicchat.yaml` to the two `llm` commands for ToxicChat.
Stored answers are not asked for again. Keys go in `.env`, see `.env.example`.
Model versions are in `configs/`, all other commands in `uv run silence-as-safety --help`.

## Human labels

Three people read 180 excerpts from each dataset and answered "yes", "no" or "can't tell".
`data/annotations/` has their answers and the text ids, but no texts.
For Dreaddit they read another copy of the dataset, where some texts differ slightly from ours.

The rules for ToxicChat were written down before the runs and before the first human answer: [docs/decision_rule.md](docs/decision_rule.md).

## Repository

```
configs/             models, prompts, settings
data/annotations/    human answers
data/manifests/      ids, groups and labels of the texts
results/llm/         stored LLM answers
results/runs/        predictions of every model
results/paper/       numbers, tables and figures of the paper
src/                 the code
```

The repository also holds SDCNL, a third dataset that is not in the paper.

## Data and licence

The texts are not included. `prepare` downloads them from their sources:

| Dataset | Source | Licence |
|---|---|---|
| Dreaddit | `asmaab/dreaddit` on Hugging Face | none stated |
| ToxicChat | `lmsys/toxic-chat` on Hugging Face | CC BY-NC 4.0 |
| SDCNL | the authors' GitHub repository | none stated |

Code: MIT. Human labels and derived tables: CC BY 4.0.

## Citation

See [CITATION.cff](CITATION.cff).
