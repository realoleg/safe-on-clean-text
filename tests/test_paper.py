import re

import pandas as pd
import pytest
from conftest import REPO

from safe_on_clean_text.config import load_config
from safe_on_clean_text.evaluation.people import RATERS
from safe_on_clean_text.paper.build import differences
from safe_on_clean_text.paper.figures import plot_answers, plot_queue, plot_words_kept
from safe_on_clean_text.paper.tables import as_printed, queue_points, single_answers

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
def test_figure_2_equals_the_stored_answers_table(dataset):
    stored = pd.read_csv(REPO / f"results/{dataset}/answers.csv")
    stored = stored[stored["alpha"] == 0.1].set_index(["model", "condition", "method", "class", "metric"])["median"]
    points = pd.read_csv(PAPER / "figures/figure2_queue.csv")
    points = points[points["dataset"] == NAMES[dataset]]
    assert len(points) == 24
    keys = {NAMES[key]: key for key in [*CONFIG["llms"], "whole", "cut", "needed", "queue_per_1000"]}
    places = {"whole": ("clean", "M1"), "cut": ("head_25", "M1"), "needed": ("head_25", "M3")}
    for row in points.itertuples():
        place = (f"{keys[row.who]}_s_tok_P1", *places[keys[row.case]])
        if row.quantity == NAMES["queue_per_1000"]:
            assert row.value == stored[(*place, "all", "queue_per_1000")]
        else:
            assert row.value == pytest.approx(100 * (1 - stored[(*place, "risk", "sensitivity")]))


@requires_outputs
def test_table_1_rounds_the_values_of_the_interval_table():
    table = pd.read_csv(PAPER / "tables/table1_remedies.csv").set_index(["case", "who"])
    exact = pd.read_csv(PAPER / "tables/appendix_main_text.csv")
    exact = exact[exact["shown_in"] == "Table 1"]
    assert len(exact) == 2 * len(table) == 48
    columns = {NAMES[name]: name for name in table.columns}
    for row in exact.itertuples():
        assert abs(table.loc[(row.case, row.who), columns[row.quantity]] - row.value) <= 0.5


def test_only_the_raters_set_the_order_of_figure_1():
    rows = [("yes", "no", "yes"), ("no", "no", "cant_tell"), ("yes", "yes", "yes"), ("cant_tell", "yes", "cant_tell")]
    single = pd.DataFrame(rows, columns=RATERS).assign(
        item=["D", "C", "B", "A"], label=1, condition="head_25", llm=["no", "yes", "no", "yes"]
    )
    other = {"llm": ["yes", "no", "yes", "no"]}
    orders = [
        single_answers({"data": {"single": table}}, RATERS, ["llm"])["item"].tolist()
        for table in (single, single.assign(**other))
    ]
    # B has three times "yes", D and A the same sum with rater A saying "yes" to D, C leans to "no".
    assert orders == [["B", "D", "A", "C"]] * 2


def test_figures_are_the_same_files_when_drawn_again(tmp_path):
    llms, choices = CONFIG["llms"], ["yes", "no", "cant_tell"]
    single = pd.DataFrame(dict.fromkeys([*RATERS, *llms], choices * 2))
    single["dataset"] = ["dreaddit"] * 3 + ["toxicchat"] * 3
    queue = pd.DataFrame(
        [
            (dataset, llm, case, quantity, value)
            for dataset in ("dreaddit", "toxicchat")
            for llm in llms
            for case, value in (("whole", 400.0), ("cut", 150.0), ("needed", 600.0))
            for quantity in ("queue_per_1000", "missed_per_100")
        ],
        columns=["dataset", "who", "case", "quantity", "value"],
    )
    lines = pd.DataFrame(
        [(llm, kept, "sensitivity", 0.5, 0.4, 0.6) for llm in llms for kept in (100, 25)],
        columns=["model", "words_kept", "quantity", "value", "low", "high"],
    )
    for folder in ("first", "second"):
        plot_answers(single, RATERS, llms, NAMES, tmp_path / folder / "answers")
        plot_queue(queue, llms, NAMES, tmp_path / folder / "queue")
        plot_words_kept(lines, {"LLMs": llms, "again": llms}, NAMES, tmp_path / folder / "lines")
    assert len(list((tmp_path / "first").iterdir())) == 6
    assert differences(tmp_path / "first", tmp_path / "second") == []


@requires_outputs
@pytest.mark.parametrize(
    "name, width", [("figure1_answers", 16.0), ("figure2_queue", 7.7), ("appendix_words_kept", 16.0)]
)
def test_figures_have_the_printed_width(name, width):
    pdf = (PAPER / f"figures/{name}.pdf").read_bytes()
    points = float(re.search(rb"/MediaBox \[ 0 0 ([\d.]+)", pdf).group(1))
    assert points / 72 * 2.54 == pytest.approx(width, abs=1e-4)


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


def test_misses_are_the_complement_of_sensitivity_with_ordered_ends():
    row = {"model": "m", "quantity": "sensitivity", "value": 0.9, "low": 0.8, "high": 0.97}
    printed = as_printed(pd.DataFrame([row, row | {"quantity": "queue_per_1000"}, row | {"quantity": "auroc"}]))
    assert printed["quantity"].tolist() == ["missed_per_100", "queue_per_1000"]
    assert printed[["value", "low", "high"]].iloc[0].tolist() == pytest.approx([10, 3, 20])
    assert printed[["value", "low", "high"]].iloc[1].tolist() == [0.9, 0.8, 0.97]


def test_figure_2_tells_the_three_cases_apart():
    rows = [
        ("clean", "whole_90", 0.9),
        ("head_25", "whole_90", 0.5),
        ("head_25", "same_90", 0.8),
        ("clean", "whole_95", 0),
    ]
    answers = pd.DataFrame(rows, columns=["text", "threshold", "value"]).assign(
        dataset="dreaddit", model="qwen", prompt="P1", quantity="sensitivity", low=0.0, high=1.0, **{"class": "risk"}
    )
    points = queue_points(answers, CONFIG).set_index("case")["value"]
    assert points.to_dict() == pytest.approx({"whole": 10, "cut": 50, "needed": 20})
