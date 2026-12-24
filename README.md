# Safe on Clean Text

Text screening with split conformal prediction. A threshold calibrated on whole texts promises to find 90% of the risk
class. This repository measures what happens to that promise when the text is cut or damaged.

It holds the code, the stored predictions of eight models and the cached LLM answers for two public Reddit datasets:
Dreaddit (posts labelled as stress) and SDCNL (posts labelled as suicidal ideation). The labels are not diagnoses, and
this is not a clinical tool. A third dataset, ToxicChat (chatbot messages labelled as toxic), tests whether the finding
holds elsewhere; the rule for that is fixed in [`docs/decision_rule.md`](docs/decision_rule.md).

The first study, with all its analyses, tables and figures, is at tag `v1.0`.

## Quick start

You need [uv](https://docs.astral.sh/uv/), about 2 GB of disk space and an internet connection. No GPU or API key is
needed for these steps.

```shell
uv sync
uv run safe-on-clean-text prepare
uv run safe-on-clean-text report results/runs/dreaddit/qwen_s_tok_P1/seed_P1/predictions.csv.gz --output-dir my_report
```

`prepare` downloads the datasets at pinned versions and writes the splits and the degraded texts. `git status` should
stay clean afterwards.

`report` evaluates one predictions file on 1,000 resplits of calibration and test (`--n-replicates 50` for a quick
look). In every resplit each group (post, author or near-identical messages) goes to one side with probability 1/2. It writes `long.parquet` (one row per resplit), `summary.csv` and `report.csv`. Add
`--config configs/sdcnl.yaml` or `--config configs/toxicchat.yaml` for runs on the other datasets.

`answers` writes one table for all stored runs of a dataset: the shares of the four answers (only risk, only safe, both,
empty), sensitivity, the queue per 1,000 texts and AUROC, each with its paired change against `clean`. It has them for
thresholds from whole texts (M1) and from texts cut the same way (M3). For ToxicChat it also applies the decision rule.

```shell
uv run safe-on-clean-text answers --config configs/toxicchat.yaml --output-dir my_answers
```

`prompts` compares the LLM prompts on Dreaddit (`P1cut`, `P1neutral` and `P1unsure` in `configs/dreaddit.yaml`): a warning
that the post may be cut off against a neutral line of the same kind, and the answer "Can't tell", also as a reason to put
a post in the queue. It also compares the first and second answers of the API models to the same 100 posts.

```shell
uv run safe-on-clean-text prompts --output-dir my_prompts
```

A predictions file needs one row per (id, split, condition) for all calibration and test ids, with the columns `id`,
`split`, `condition`, `label` (1 = risk class), `n_words`, `prob_stress`, `logit_stress` and `logit_not_stress`. In
every dataset "stress" in a column name means the risk class.

## Methods and metrics

| Method | Calibration |
| --- | --- |
| M0 | one threshold for all texts, calibrated on whole texts |
| M1 | one threshold per class, calibrated on whole texts |
| M3 | one threshold per class, calibrated on texts degraded in the same way as the test texts |

All methods run at α = 0.10, 0.05 and 0.20. The conditions are whole texts (`clean`), the first or last 75, 50 or 25% of the
words (`head_*`, `tail_*`), word deletion (`del_*`), typos (`typo_*`) and the first 160 characters (`chars_160`, LLMs and moderators only).

c₀ and c₁ are the coverages of the non-risk and the risk class. The set {risk} flags a text, {not risk} dismisses it, and
a full or empty set refers it to a human. Workload counts every text that is not dismissed, so it includes empty sets.

## Rebuild the predictions

Not needed for the steps above. Encoders and local LLMs need Apple silicon.

| Command | Time (MacBook Air M2) |
| --- | --- |
| `uv run safe-on-clean-text train baselines` | seconds |
| `uv run safe-on-clean-text train encoders` | 2.5 h (SDCNL: 0.5 h) |
| `uv run safe-on-clean-text llm run --model qwen` | 8 h (SDCNL: 2.5 h) |
| `uv run safe-on-clean-text llm run --model gemma` | 10 h |
| `uv run safe-on-clean-text llm run --model gpt` | 2 h, about $2 |
| `uv run safe-on-clean-text llm run --model deepseek` | 1 h, about $1.50 |
| `uv run safe-on-clean-text llm repeat --model gpt` (or `deepseek`) | 1 min, second answers for 100 posts |
| `uv run safe-on-clean-text llm export` | seconds, turns cached answers into predictions |

All of them use Dreaddit by default and take `--config configs/sdcnl.yaml`; the `llm` commands also take
`--config configs/toxicchat.yaml`, where the models are `qwen`, `gemma`, `gpt`, `deepseek`, `llamaguard` and
`qwen3guard`. Complete encoder runs are skipped and cached
LLM answers are not requested again, so nothing is trained or called for the runs stored here. `train baselines` and
`llm export` write over the stored files. Encoder training on Apple GPUs is not bit-identical between runs.

For Qwen, Gemma and GPT-4.1 mini the Dreaddit answers to `chars_160` are in run folders of their own, `*_P1_chars160`, next
to the same whole posts. `P1unsure` runs have a column `prob_unsure`, the probability of "Can't tell".

`llm preflight` checks on a few texts outside the pool that a model answers in the expected form. GPT needs
`OPENAI_API_KEY`, DeepSeek `DEEPSEEK_API_KEY`, and the gated MentalRoBERTa and Llama Guard `HF_TOKEN`. Put them in
`.env`, see `.env.example`.

## Layout

| Path | Content |
| --- | --- |
| `src/safe_on_clean_text/` | the package and the command line |
| `configs/` | all settings; `sdcnl.yaml` and `toxicchat.yaml` extend `dreaddit.yaml` |
| `docs/decision_rule.md` | definitions and the rule for ToxicChat, fixed before its runs |
| `data/manifests/` | ids of every split (ToxicChat: also labels, groups and the jailbreak label) and checksums of the generated files |
| `data/processed/<dataset>/` | data reports; the texts are written here by `prepare` and never committed |
| `results/runs/<dataset>/<model>/seed_<seed>/` | predictions and `run_meta.json` of every run |
| `results/<dataset>/answers.csv` | the answers table of all stored runs |
| `results/toxicchat/` | also the decision; `old_splits/` holds the first decision and its table, `old_groups/` the same with the first grouping rule (see the note in `docs/decision_rule.md`) |
| `results/dreaddit/` | also the tables of `prompts` |
| `results/llm/<dataset>/cache/` | LLM answers, stored under a hash of the request; `cache_repeat/` holds the second answers |

No committed file contains post text. The `run_meta.json` files are records of the original runs, so they can name
settings and commits that no longer exist.

Checks: `uv run ruff check src tests && uv run ruff format --check src tests && uv run pytest`. `uv run pytest -m network`
repeats the data preparation from scratch.

## Models and data

Every Hugging Face model is pinned to a revision in `configs/`. Those of the first five models were read from the local
cache after the runs.
The cache also held a second MentalRoBERTa snapshot (`115edd28`), downloaded seconds before the one below.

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

The code is under the MIT licence ([`LICENSE`](LICENSE)). To cite it, use [`CITATION.cff`](CITATION.cff).
