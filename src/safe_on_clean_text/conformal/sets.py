from __future__ import annotations

import numpy as np
import pandas as pd

from safe_on_clean_text.conformal.scores import true_class_scores
from safe_on_clean_text.conformal.thresholds import conformal_threshold


def predict_sets(calibration: pd.DataFrame, test: pd.DataFrame, alpha: float) -> np.ndarray:
    """
    Class-conditional split conformal sets (n_test x 2, boolean): label y is in the set if its score is at or below the
    threshold from the calibration texts of class y.
    """

    scores, labels = true_class_scores(calibration), calibration["label"].to_numpy()
    thresholds = [conformal_threshold(scores[labels == label], alpha) for label in (0, 1)]
    return test[["score_0", "score_1"]].to_numpy() <= np.array(thresholds)
