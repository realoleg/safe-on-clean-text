import math

import numpy as np
import pandas as pd
import pytest
from conftest import lac_frame
from scipy.stats import betabinom

from safe_on_clean_text.conformal.methods import predict_sets
from safe_on_clean_text.conformal.scores import true_class_scores
from safe_on_clean_text.conformal.thresholds import conformal_threshold


def split(rng, n_calibration, n_test):
    prob = rng.beta(2, 2, size=n_calibration + n_test)
    frame = lac_frame(prob, rng.random(len(prob)) < prob)
    return frame[:n_calibration], frame[n_calibration:]


def test_sets_use_one_threshold_per_class(rng):
    calibration, test = split(rng, 500, 400)
    scores = true_class_scores(calibration)
    thresholds = [conformal_threshold(scores[calibration["label"] == label], 0.1) for label in [0, 1]]
    assert thresholds[0] != thresholds[1]
    expected = np.column_stack([test[f"score_{label}"] <= thresholds[label] for label in [0, 1]])
    assert np.array_equal(predict_sets(calibration, test, 0.1), expected)


def test_a_score_equal_to_the_threshold_is_in_the_set():
    calibration = pd.DataFrame({"label": [0] * 9 + [1] * 9, "score_0": [2.0] * 18, "score_1": [3.0] * 18})
    test = pd.DataFrame({"score_0": [2.0, 2.1], "score_1": [3.1, 3.0]})
    assert predict_sets(calibration, test, 0.1).tolist() == [[True, False], [False, True]]


@pytest.mark.parametrize("alpha", [0.1, 0.05])
def test_coverage_of_each_class_follows_the_theory(rng, alpha):
    """About 95% of draws inside the central 95% of BetaBinomial(m, n + 1 - l, l) / m, l = floor((n + 1) alpha)."""
    repeats, inside = 300, np.zeros(2)
    for _ in range(repeats):
        calibration, test = split(rng, 700, 715)
        sets, labels = predict_sets(calibration, test, alpha), test["label"].to_numpy()
        for label in [0, 1]:
            n, m = (calibration["label"] == label).sum(), (labels == label).sum()
            ell = math.floor((n + 1) * alpha)
            low, high = betabinom(m, n + 1 - ell, ell).ppf([0.025, 0.975]) / m
            inside[label] += low <= sets[labels == label, label].mean() <= high
    assert ((inside / repeats >= 0.90) & (inside / repeats <= 0.99)).all()
