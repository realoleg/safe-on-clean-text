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
