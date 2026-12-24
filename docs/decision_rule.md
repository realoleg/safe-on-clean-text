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
