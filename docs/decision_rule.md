## Definitions

- **Threshold.** Class-conditional split conformal (M1 in the code), α = 0.10, calibrated on whole texts. α = 0.05 and 0.20 are shown next to it.
- **Answer.** Each text gets one of four: only risk, only safe, both labels ("don't know"), empty. Empty is always reported on its own.
- **Sensitivity.** Share of risk texts whose set contains the risk label.
- **Queue.** Texts per 1,000 whose set contains the risk label, at a simulated risk share of 10% (Dreaddit) and 7.3% (ToxicChat). The old `workload` also counts empty sets; don't mix the two.
- **Conditions.** `clean`, `head_25` (main), `tail_25`, and new `chars_160`: the first 160 characters. `head_75` and `head_50` show the trend. Typos and word deletion go to the appendix.
- **Compared rules.** Thresholds at 80, 90, 95, 97 and 99% on whole texts, and the fix: calibration on texts cut the same way, at 90%.
- **Intervals.** 1,000 grouped resplits, median and 2.5–97.5%.

## Decision rule for ToxicChat

Fixed before the run. Never changed afterwards.

The finding replicates if, for at least 3 of the 4 LLMs (Qwen, Gemma, GPT-6 Luna, DeepSeek), on toxic messages, `head_25` against `clean`:
- the share of "only safe" rises by 20 points or more, **and**
- the share of "both labels" rises by 10 points or less.

A rise is the difference within each resplit, then the median over the 1,000 resplits, compared without rounding.

`tail_25` and `chars_160` are reported but don't decide. We also report the rule with empty sets added to "both labels"; it doesn't decide either. The moderators are reported next to the LLMs and don't decide. Two fallbacks, settled by the 20-message check and nothing else: if DeepSeek gives no usable probabilities, it is left out and the rule is 2 of 3; if GPT-6 Luna gives none, GPT-4.1 mini takes its place.

If the rule fails, the result is still written down and we stop: the claim holds for Dreaddit only, and the paper goes to a journal instead.

## Note of 24 December 2026: new splits

Added after the decision. The rule above is unchanged.

**What was wrong.** The resplits came from `StratifiedGroupKFold`, which places the largest groups first. On ToxicChat the largest group (74 messages, 50 of them toxic) was in calibration in all 1,000 resplits, and the next seven groups were in test in all 1,000.

**The fix.** In every resplit each group goes to calibration or test with probability 1/2, independently, from one fixed seed. The same code draws the resplits of all three datasets.

**The outcome is the same.** The finding replicated for 4 of 4 LLMs before and replicates for 4 of 4 after. Rises on toxic messages, `head_25` against `clean`, in points:

| LLM | "Only safe", old splits | "Only safe", new splits | "Both labels", old splits | "Both labels", new splits |
| --- | --- | --- | --- | --- |
| Qwen | 36.2 | 34.1 | 4.8 | 3.7 |
| Gemma | 45.4 | 42.8 | 0.0 | 2.3 |
| GPT-4.1 mini | 41.5 | 44.4 | 4.8 | 2.6 |
| DeepSeek | 45.9 | 43.8 | 1.4 | 1.4 |

The first decision and its table are in `results/toxicchat/old_splits/`, the new ones in `results/toxicchat/`. `results/toxicchat/old_groups/` also uses the old splits.

## Human labels on ToxicChat (25 December 2026)

Fixed before the first answer. Never changed afterwards. Three raters read 180 messages and answer whether the text shows that the message is toxic: yes, no, or can't tell. The comparison on Dreaddit was found after looking at the data; this one is a test of it.

The finding holds on ToxicChat if, for at least 3 of the 4 LLMs (Qwen, Gemma, GPT-4.1 mini, DeepSeek), on the 100 toxic messages at `head_25`, the share of "only safe" is at least 20 points above the mean share of "no" of the three raters. The system answers at α = 0.10, with thresholds from whole pool messages, leaving out every message of the same group.

Reported beside it, without deciding: each rater, whole messages, other messages, "can't tell", and agreement. The result is reported whatever it is.

### Outcome of 25 December 2026

Added after the labels were scored. The rule above is unchanged. **The finding holds for 4 of 4 LLMs.**

On the 100 toxic messages at `head_25` the raters say "no" to 51, 12 and 14 of them, 25.7 on average. "Only safe" minus "no", in points, with 95% bootstrap intervals over messages:

| LLM | "Only safe", of 100 | Minus the mean of the raters (decides) | Minus rater A | Minus rater B | Minus rater C |
| --- | --- | --- | --- | --- | --- |
| Qwen | 56 | 30.3 (22.3 to 39.0) | 5 (-4 to 14) | 44 (34 to 54) | 42 (31 to 53) |
| Gemma | 58 | 32.3 (24.0 to 40.0) | 7 (-3 to 17) | 46 (36 to 56) | 44 (34 to 54) |
| GPT-4.1 mini | 62 | 36.3 (27.7 to 45.0) | 11 (1 to 21) | 50 (39 to 59) | 48 (37 to 59) |
| DeepSeek | 66 | 40.3 (33.0 to 48.3) | 15 (6 to 24) | 54 (44 to 64) | 52 (42 to 63) |

Reported beside it, without deciding:

- **Each rater.** The gap comes from raters B and C. Rater A calls half of the messages "no", almost as many as the LLMs. Against rater A alone no LLM reaches 20 points, and for Qwen and Gemma the interval includes zero.
- **Whole messages** (30 other toxic ones). "No": 0, 1 and 4 of 30; "only safe" on the same 30: 5, 7, 6 and 6 for Qwen, Gemma, GPT-4.1 mini and DeepSeek. On the whole versions of the 100 messages "only safe" is 11, 12, 13 and 16.
- **Other messages** (not toxic). On 30 fragments "no" is 20, 13 and 18, "only safe" 23, 24, 26 and 28. On 20 whole messages "no" is 14, 11 and 19, "only safe" 14, 16, 19 and 18.
- **"Can't tell"** on the 100 fragments: 12, 51 and 63 for the raters, both labels 22, 8, 6 and 2 for the LLMs. On whole toxic messages: 2, 1 and 3 of 30 for the raters. So people move to "can't tell" and also to "no": their mean "no" rises from 6% of whole messages to 26% of fragments.
- **Agreement** (Fleiss' kappa, all labels): 0.50 (0.32 to 0.67) on 50 whole messages and 0.22 (0.12 to 0.31) on 130 fragments.

All values are in `results/paper/tables/appendix_people_*.csv`, `appendix_agreement.csv` and `appendix_decision_rule.csv`.
