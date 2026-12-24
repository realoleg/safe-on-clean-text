import numpy as np
import pandas as pd
from conftest import lac_frame

from safe_on_clean_text.conformal.methods import predict_sets
from safe_on_clean_text.conformal.metrics import INDICATORS, triage_frame
from safe_on_clean_text.conformal.scores import true_class_scores
from safe_on_clean_text.conformal.thresholds import conformal_threshold


def split(rng, n_calibration=500, n_test=400):
    prob = rng.beta(2, 2, size=n_calibration + n_test)
    labels = (rng.random(len(prob)) < prob).astype(int)
    return lac_frame(prob[:n_calibration], labels[:n_calibration]), lac_frame(
        prob[n_calibration:], labels[n_calibration:]
    )


def test_class_conditional_sets_use_one_threshold_per_class(rng):
    calibration, test = split(rng)
    scores = true_class_scores(calibration)
    thresholds = [conformal_threshold(scores[calibration["label"] == label], 0.1) for label in [0, 1]]
    expected = np.column_stack([test[f"score_{label}"] <= thresholds[label] for label in [0, 1]])
    assert np.array_equal(predict_sets(calibration, test, "M1", 0.1)[0], expected)


def test_triage_indicators():
    sets = np.array([[True, False], [False, True], [True, True], [False, False]])
    labels = np.array([0, 0, 1, 1])
    frame = triage_frame(sets, labels)
    assert list(frame.columns) == INDICATORS
    expected = pd.DataFrame(
        {
            "covered": [1, 0, 1, 0],
            "set_size": [1, 1, 2, 0],
            "singleton": [1, 1, 0, 0],
            "empty": [0, 0, 0, 1],
            "full": [0, 0, 1, 0],
            "flag": [0, 1, 0, 0],
            "dismiss": [1, 0, 0, 0],
            "workload": [0, 1, 1, 1],
            "uncertainty_referral": [0, 0, 1, 1],
        },
        dtype=float,
    )
    pd.testing.assert_frame_equal(frame, expected)
