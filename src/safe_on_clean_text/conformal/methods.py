from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from safe_on_clean_text.conformal.scores import true_class_scores
from safe_on_clean_text.conformal.thresholds import conformal_threshold


@dataclass(frozen=True)
class Method:
    """
    A split-conformal method. calibration: "clean" (clean calibration) or "matched" (calibration in the test condition);
    by_class: one threshold per candidate class instead of one for all.
    """

    calibration: str
    by_class: bool = True


METHODS: dict[str, Method] = {
    "M0": Method("clean", by_class=False),  # marginal
    "M1": Method("clean"),  # class-conditional (Mondrian)
    "M3": Method("matched"),  # class-conditional, matched degradation
}


def predict_sets(calibration: pd.DataFrame, test: pd.DataFrame, method: str, alpha: float) -> tuple[np.ndarray, int]:
    """
    Prediction sets (n_test x 2 boolean) of one method; class y is included if s(x, y) <= its threshold.
    Returns the sets and the number of +inf thresholds (too few calibration examples: the label is always included).
    """

    scores = true_class_scores(calibration)
    if METHODS[method].by_class:
        labels = calibration["label"].to_numpy()
        thresholds = [conformal_threshold(scores[labels == label], alpha) for label in [0, 1]]
    else:
        thresholds = [conformal_threshold(scores, alpha)]

    test_scores = np.column_stack([test["score_0"].to_numpy(), test["score_1"].to_numpy()])
    return test_scores <= np.array(thresholds), int(np.isinf(thresholds).sum())
