import numpy as np
import pandas as pd
import pytest
from conftest import REPO, lac_frame, log_odds_frame

from safe_on_clean_text.conformal.methods import predict_sets
from safe_on_clean_text.conformal.scores import score_frame

ALPHAS = [0.1, 0.05]


def synthetic(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    prob = rng.uniform(0.02, 0.98, size=n)
    return prob, (rng.random(n) < prob).astype(int)


def all_sets(frame: pd.DataFrame, n_calibration: int) -> dict[float, np.ndarray]:
    return {alpha: predict_sets(frame[:n_calibration], frame[n_calibration:], alpha) for alpha in ALPHAS}


def test_log_odds_scores_give_the_lac_sets(rng):
    """s_y = log p_other - log p_y is a strictly increasing transform of 1 - p_y: identical sets."""
    for _ in range(20):
        prob, labels = synthetic(rng, 700 + 715)
        planned = all_sets(lac_frame(prob, labels), 700)
        log_odds = all_sets(log_odds_frame(prob, labels), 700)
        for key, sets in planned.items():
            assert np.array_equal(sets, log_odds[key]), key


def test_infinite_scores_never_give_nan_and_an_infinite_threshold_includes_every_label():
    true_scores = np.r_[np.zeros(70), np.full(30, np.inf)]
    calibration = pd.concat(
        [
            pd.DataFrame({"label": 0, "score_0": true_scores, "score_1": -true_scores}),
            pd.DataFrame({"label": 1, "score_0": -true_scores, "score_1": true_scores}),
        ]
    )
    test = pd.DataFrame(
        {"label": [0, 1, 0, 1], "score_0": [np.inf, -np.inf, 0.0, 0.0], "score_1": [-np.inf, np.inf, 0.0, 0.0]}
    )
    assert predict_sets(calibration, test, 0.1).all()


@pytest.mark.parametrize("temperature", [0.3, 1.7, 7.0])
def test_temperature_scaling_does_not_change_any_set(rng, temperature):
    prob, labels = synthetic(rng, 700 + 715)
    frame = log_odds_frame(prob, labels)
    scaled = frame.assign(score_0=frame["score_0"] / temperature, score_1=frame["score_1"] / temperature)
    original, rescaled = all_sets(frame, 700), all_sets(scaled, 700)
    for key in original:
        assert np.array_equal(original[key], rescaled[key]), key


def test_temperature_scaling_does_not_change_the_sets_of_a_stored_run():
    predictions = pd.read_csv(REPO / "results/runs/dreaddit/distilbert/seed_42/predictions.csv.gz")
    clean = predictions[predictions["condition"] == "clean"]
    calibration = score_frame(clean[clean["split"] == "calibration"])
    test = score_frame(clean[clean["split"] == "test"])
    original = predict_sets(calibration, test, 0.1)
    for temperature in [0.5, 1.3, 4.0]:
        scaled = [
            frame.assign(score_0=frame["score_0"] / temperature, score_1=frame["score_1"] / temperature)
            for frame in (calibration, test)
        ]
        assert np.array_equal(original, predict_sets(*scaled, 0.1))
