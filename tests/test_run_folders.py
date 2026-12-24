import json

import numpy as np
import pandas as pd
import pytest
from conftest import REPO

RUN_FOLDERS = sorted(path.parent for path in (REPO / "results/runs").rglob("run_meta.json"))
REQUIRED = ["id", "split", "condition", "label", "n_words"]


def test_every_run_folder_is_found():
    # Dreaddit 41 (TF-IDF, 15 encoder, 25 LLM), SDCNL 7 (TF-IDF, 5 DistilBERT, 1 Qwen),
    # ToxicChat 7 (4 LLMs, 2 moderators, one of them in two readings).
    assert len(RUN_FOLDERS) == 55


@pytest.mark.parametrize("run_dir", RUN_FOLDERS, ids=lambda p: str(p.relative_to(REPO / "results/runs")))
def test_run_folder(run_dir):
    meta = json.loads((run_dir / "run_meta.json").read_text())
    predictions = pd.read_csv(run_dir / "predictions.csv.gz")
    assert set(REQUIRED) <= set(predictions.columns)
    assert not any("text" in column for column in predictions.columns)
    assert not predictions.duplicated(["id", "split", "condition"]).any()
    assert len(meta["commit"]) == 40
    probabilities = predictions[["prob_not_stress", "prob_stress"]].to_numpy()
    assert np.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    if "best_checkpoint_check" in meta:  # encoder runs trained with the best-checkpoint reload check
        assert meta["best_checkpoint_check"]["passed"] and meta["validation_macro_f1_check"]["equal"]
