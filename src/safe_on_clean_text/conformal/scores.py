from __future__ import annotations

import numpy as np
import pandas as pd

RISK_CLASS = 1


def score_frame(predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Predictions of one (split, condition) with LAC scores in log-odds, s_y = log p_other - log p_y, from the stored
    logits / log-probabilities (for numerical precision: a strictly increasing transform of 1 - p_y in the binary case,
    so the sets are the LAC sets, without the float64 rounding of 1 - p near 0 / 1). Exact 0 / 1 probabilities give
    +-inf, never NaN.
    """

    logits = predictions[["logit_not_stress", "logit_stress"]].to_numpy(dtype=np.float64)
    margin = logits[:, 1] - logits[:, 0]
    assert not np.isnan(margin).any(), "log-odds score is NaN"
    return predictions.assign(score_0=margin, score_1=-margin).reset_index(drop=True)


def true_class_scores(frame: pd.DataFrame) -> np.ndarray:
    return np.where(frame["label"].to_numpy() == 1, frame["score_1"].to_numpy(), frame["score_0"].to_numpy())
