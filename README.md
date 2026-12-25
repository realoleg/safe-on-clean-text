# Conformal LLM Screening Reads Silence as Safety

Code, stored predictions, human labels and results of the paper *Conformal LLM Screening Reads Silence as Safety*.

A screening system reads texts and sends the risky ones to a human queue. Split conformal prediction sets its threshold
on whole texts and promises to find 90% of the risk class. We cut the texts and compare the system with people. When
text is missing, people mostly say "can't tell" more often, while LLM screening says "safe". So the review queue gets
shorter exactly when it should grow.

- **People and LLMs.** Out of 100 fragments of risk texts, three raters call 14 (Dreaddit) and 26 (ToxicChat) safe on
  average, four LLMs 49 to 69. The raters differ: on ToxicChat one of them says "no" to 51, almost as often as the LLMs.
- **The queue.** On the first quarter of a text it gets about two to four times shorter, and the LLMs miss 44 to 64 of
  100 risk texts instead of 10.
- **What helps.** Calibration on texts cut in the same way keeps the promise, with a queue longer than for whole texts. A
  warning in the prompt changes little.

The datasets are Dreaddit (Reddit posts labelled as stress), ToxicChat (chatbot messages labelled as toxic) and SDCNL
(Reddit posts labelled as suicidal ideation). The labels are not diagnoses, and this is not a clinical tool.

## Rebuild the paper

You need [uv](https://docs.astral.sh/uv/). No GPU, API key or dataset download is needed.

```shell
uv sync
uv run safe-on-clean-text paper
```

This takes about 5 minutes on a MacBook Air M2 and writes every number, table and figure to `results/paper/` from the
stored predictions, the human labels and the manifests. `git status` should stay clean. `paper --check` builds in a
temporary folder and compares with the committed files. Numbers may differ in the last digits on other processors, which
the check allows; figure files are identical on Apple silicon only.

| Path in `results/paper/` | Content |
| --- | --- |
| `figures/` | every figure as PDF and PNG, with the plotted numbers as CSV |
| `tables/` | every table as tidy CSV |
| `numbers.csv` | the numbers the text quotes: name, value, interval, counts, source |
| `asset_list.csv` | every figure and table, its files and what it is built from |

## How it works

Each text gets one of four answers: only risk, only safe, both labels, or empty. A text is in the queue if its answer
has the risk label. Sensitivity is the share of risk texts in the queue. The queue is counted per 1,000 texts, at a risk
share of 10% (Reddit) or 7.3% (ToxicChat). When texts are cut, some leave the queue and some join it. The share of these
changes that leave the queue is counted at the same risk share.

| Threshold | In the code | Calibration |
| --- | --- | --- |
| whole texts | M1 | one threshold per class, from whole texts |
| same cut | M3 | one threshold per class, from texts cut in the same way as the test texts |

Every value is the median over 1,000 random splits of the pool into calibration and test, with the 2.5-97.5% range.
Texts of one post, one author or one message template always stay on the same side. The rule for ToxicChat was fixed
before its runs, see [`docs/decision_rule.md`](docs/decision_rule.md).

The score of an LLM is P(Yes) against P(No) at the first answer token, each summed over four spellings. The APIs return
only the 20 most likely tokens; a spelling that is not among them counts with the smallest returned probability.

**Human labels.** Three raters read 180 excerpts of each dataset and said whether they show stress or toxicity: "yes",
"no" or "can't tell". `data/annotations/` has ids and answers, no text. The rule for ToxicChat was fixed before the first
answer; the comparison on Dreaddit was found after looking at the data.

- The 100 risk fragments are first quarters on ToxicChat, but 50 first and 50 last quarters on Dreaddit.
- People read other whole texts than the ones the fragments come from.
- The raters agree weakly on fragments (Fleiss' kappa 0.16 and 0.22), so every rater is shown.
- The raters read another copy of Dreaddit, where some texts differ slightly from ours. Read the file as text: a
  spreadsheet turns the post id `887e64` into a number.

**Figures** have the printed size of the ACL style: 16 cm for the full width, 7.7 cm for one column. Their font is STIX
General, a free Times clone that comes with matplotlib. The style is in `src/safe_on_clean_text/paper/style.py`.

## Where things are

| Path | Content |
| --- | --- |
| `src/safe_on_clean_text/` | the package and the command line |
| `configs/` | all settings; `paper.yaml` for the paper, one file per dataset |
| `data/manifests/` | ids of every split, groups and labels of the pools, checksums of the generated files |
| `data/processed/` | data reports; `prepare` writes the texts here, and they are never committed |
| `results/runs/<dataset>/<model>/` | predictions and `run_meta.json` of every run |
| `results/llm/<dataset>/` | cached LLM answers, stored under a hash of the request |
| `results/<dataset>/` | full tables of `answers` and `prompts`; for ToxicChat also the decision |
| `results/toxicchat/old_splits/`, `old_groups/` | the decision before the splits and the grouping were fixed |

Column names say `stress` for the risk class in every dataset. `run_meta.json` files are records of the original runs, so
they can name settings and commits that no longer exist. The first study is at tag `v1.0`.

## Other commands

| Command | What it does |
| --- | --- |
| `prepare` | downloads the datasets at pinned versions and writes splits and cut texts, < 1 min |
| `answers --config <config> --output-dir <folder>` | answers, sensitivity, queue and AUROC of all stored runs of a dataset |
| `prompts --output-dir <folder>` | the warning, "Can't tell" and repeated answers on Dreaddit |

All start with `uv run safe-on-clean-text`. Checks:
`uv run ruff check src tests && uv run ruff format --check src tests && uv run pytest`. `uv run pytest -m network`
repeats the data preparation from scratch.

## Rebuild the predictions

Not needed for the paper outputs. Run `prepare` first. Encoders and local LLMs need Apple silicon.

| Command | Time (MacBook Air M2) |
| --- | --- |
| `uv run safe-on-clean-text train baselines` | seconds |
| `uv run safe-on-clean-text train encoders` | 2.5 h (SDCNL: 0.5 h) |
| `uv run safe-on-clean-text llm run --model qwen` | 8 h (SDCNL: 2.5 h) |
| `uv run safe-on-clean-text llm run --model gemma` | 10 h |
| `uv run safe-on-clean-text llm run --model gpt` | 2 h, about $2 |
| `uv run safe-on-clean-text llm run --model deepseek` | 1 h, about $1.30 |
| `uv run safe-on-clean-text llm repeat --model gpt` (or `deepseek`) | 1 min, second answers for 100 posts |
| `uv run safe-on-clean-text llm export` | seconds, turns cached answers into predictions |

All of them use Dreaddit by default and, except `llm repeat`, take `--config configs/sdcnl.yaml` (its only LLM is
`qwen`). `llm run` and `llm export` also take `--config configs/toxicchat.yaml`, which adds the models `llamaguard` and
`qwen3guard`. Complete encoder runs are skipped and cached LLM answers are not requested again, so nothing is trained or
called for the runs stored here. `train baselines` and `llm export` write over the stored files. Encoder training on
Apple GPUs is not bit-identical between runs.

For Qwen, Gemma and GPT-4.1 mini the Dreaddit answers to `chars_160` are in run folders of their own, `*_P1_chars160`, next
to the same whole posts. `P1unsure` runs have a column `prob_unsure`, the probability of "Can't tell".

`llm preflight` checks on a few texts outside the pool that a model answers in the expected form. GPT needs
`OPENAI_API_KEY`, DeepSeek `DEEPSEEK_API_KEY`, and the gated MentalRoBERTa and Llama Guard `HF_TOKEN`. Put them in
`.env`, see `.env.example`.

## Models and data

Every Hugging Face model is pinned to a revision in `configs/`. Those of the first five models were read from the local
cache after the runs. The cache also held a second MentalRoBERTa snapshot (`115edd28`), downloaded seconds before the
one below.

| Model | Source | Revision |
| --- | --- | --- |
| DistilBERT | `distilbert-base-uncased` | `12040accade4e8a0f71eabdb258fecc2e7e948be` |
| RoBERTa | `roberta-base` | `e2da8e2f811d1448a5b465c236feacd80ffbac7b` |
| MentalRoBERTa | `mental/mental-roberta-base` | `610e9d35d8f2550d713579077242d5e523209cea` |
| Qwen3-4B, 4-bit | `mlx-community/Qwen3-4B-Instruct-2507-4bit` | `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` |
| Gemma 4 E4B, 4-bit | `mlx-community/gemma-4-e4b-it-OptiQ-4bit` | `e1404a83551b6eb571dc5fb0de93e52310399bcd` |
| GPT-4.1 mini | OpenAI API | `gpt-4.1-mini-2025-04-14` |
| DeepSeek V4 Pro | DeepSeek API | `deepseek-v4-pro` (not dated) |
| Llama Guard 3 1B | `meta-llama/Llama-Guard-3-1B` | `acf7aafa60f0410f8f42b1fa35e077d705892029` |
| Qwen3Guard 0.6B | `Qwen/Qwen3Guard-Gen-0.6B` | `fada3b2f655b89601929198343c94cd2f64d93cc` |

Dreaddit (Turcan and McKeown, 2019) comes from `asmaab/dreaddit` on Hugging Face, whose card declares no licence. SDCNL
(Haque et al., 2021) comes from the authors' GitHub repository, which has no licence file. ToxicChat (Lin et al., 2023)
comes from `lmsys/toxic-chat` on Hugging Face under CC BY-NC 4.0, the licence of MentalRoBERTa as well.

The code is under the MIT licence ([`LICENSE`](LICENSE)). The derived tables and the human labels are under CC BY 4.0. To
cite this work, use [`CITATION.cff`](CITATION.cff).
