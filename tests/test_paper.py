import numpy as np
import pandas as pd
import pytest
from conftest import REPO

from safe_on_clean_text.config import load_config
from safe_on_clean_text.paper.build import differences
from safe_on_clean_text.paper.figures import plot_words_kept, plot_wrong_way, spread_row

PAPER = REPO / "results/paper"
CONFIG = load_config(str(REPO / "configs/paper.yaml"))
NAMES = CONFIG["names"]
requires_outputs = pytest.mark.skipif(not PAPER.exists(), reason="run `safe-on-clean-text paper` first")


@requires_outputs
def test_asset_list_names_every_file():
    listed = set()
    for output in pd.read_csv(PAPER / "asset_list.csv")["output (under results/paper)"]:
        listed |= {output} if output.endswith(".csv") else {f"{output}{end}" for end in (".pdf", ".png", ".csv")}
    files = {str(path.relative_to(PAPER)) for path in PAPER.rglob("*") if path.suffix in {".pdf", ".png", ".csv"}}
    assert files == listed | {"asset_list.csv"}


@requires_outputs
def test_numbers_have_unique_names_and_existing_sources():
    numbers = pd.read_csv(PAPER / "numbers.csv")
    assert numbers["name"].is_unique and numbers["value"].notna().all()
    assert all((PAPER / source).exists() for source in numbers["source"].unique())
    inside = numbers.dropna(subset=["low", "high"])
    assert ((inside["low"] <= inside["value"]) & (inside["value"] <= inside["high"])).all()


@requires_outputs
@pytest.mark.parametrize("dataset", ["dreaddit", "toxicchat"])
def test_table_1_equals_the_stored_answers_table(dataset):
    stored = pd.read_csv(REPO / f"results/{dataset}/answers.csv")
    stored = stored[stored["alpha"] == 0.1].set_index(["model", "condition", "method", "class", "metric"])["median"]
    table = pd.read_csv(PAPER / "tables/table1_main.csv")
    table = table[table["dataset"] == NAMES[dataset]]
    assert len(table) == 36
    keys = {NAMES[key]: key for key in [*CONFIG["llms"], "clean", "head_25", "sensitivity", "only_safe", "both"]}
    for row in table.itertuples():
        queue = row.quantity == NAMES["queue_per_1000"]
        method = "M3" if row.threshold.startswith("same cut") else "M1"
        name = (f"{keys[row.model]}_s_tok_P1", keys[row.text], method)
        assert row.value == stored[(*name, *(("all", "queue_per_1000") if queue else ("risk", keys[row.quantity])))]


def test_figures_are_the_same_files_when_drawn_again(tmp_path):
    places = {"whole": (400, 0.9), "cut": (150, 0.5), "needed": (600, 0.9)}
    arrows = pd.DataFrame(
        [
            (d, m, point, *place)
            for d in ("dreaddit", "toxicchat")
            for m in CONFIG["llms"]
            for point, place in places.items()
        ],
        columns=["dataset", "model", "point", "queue", "sensitivity"],
    )
    lines = pd.DataFrame(
        [
            (m, kept, q, 0.5, 0.4, 0.6)
            for m in CONFIG["llms"]
            for kept in (100, 25)
            for q in NAMES
            if q == "sensitivity"
        ],
        columns=["model", "words_kept", "quantity", "value", "low", "high"],
    )
    families = {"LLMs": CONFIG["llms"], "again": CONFIG["llms"]}
    for folder in ("first", "second"):
        plot_wrong_way(arrows, NAMES, tmp_path / folder / "arrows")
        plot_words_kept(lines, families, NAMES, tmp_path / folder / "lines")
    assert len(list((tmp_path / "first").iterdir())) == 4
    assert differences(tmp_path / "first", tmp_path / "second") == []


def test_check_finds_changed_missing_and_new_files(tmp_path):
    new, old = tmp_path / "new", tmp_path / "old"
    for folder in (new, old):
        folder.mkdir()
        (folder / "same.csv").write_text("name,value\na,0.1\n")
        (folder / "changed.csv").write_text("name,value\na,0.1\n")
        (folder / "figure.png").write_bytes(b"1")
    (new / "same.csv").write_text("name,value\na,0.10000000000000002\n")
    (new / "changed.csv").write_text("name,value\na,0.1001\n")
    (new / "figure.png").write_bytes(b"2")
    (new / "extra.csv").write_text("x\n")
    (old / "gone.csv").write_text("x\n")
    assert differences(new, old) == ["changed.csv", "extra.csv", "figure.png", "gone.csv"]


def test_markers_in_a_row_keep_their_order_and_stand_apart():
    x = np.array([603.0, 568.0, 556.0, 604.0])
    row = spread_row(x, gap=44)
    assert np.argsort(row).tolist() == np.argsort(x).tolist()
    assert np.diff(np.sort(row)) == pytest.approx([44, 44, 44]) and row.mean() == pytest.approx(x.mean())
