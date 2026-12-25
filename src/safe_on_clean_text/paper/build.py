from __future__ import annotations

import json
import logging
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from safe_on_clean_text.config import load_config
from safe_on_clean_text.evaluation.answers import answers_table, decide
from safe_on_clean_text.evaluation.people import RATERS, decide_people, people_tables
from safe_on_clean_text.evaluation.prompts import prompt_tables
from safe_on_clean_text.evaluation.resplits import load_pool
from safe_on_clean_text.evaluation.strict_thresholds import threshold_table
from safe_on_clean_text.models.llm.confidence import METHOD as CONFIDENCE
from safe_on_clean_text.paper import figures, tables

PREDICTIONS = "results/runs/{}/*/seed_*/predictions.csv.gz"
NUMBER_TABLES = [
    "appendix_main_text",
    "appendix_whole_and_cut",
    "appendix_thresholds",
    "appendix_people_answers",
    "appendix_people_gaps",
    "appendix_people_quiet",
    "appendix_agreement",
    "appendix_warning",
    "appendix_unsure_share",
    "appendix_repeatability",
    "appendix_decision_rule",
    "appendix_data",
]
# Relative tolerance for numbers in the check: the last digits of a quantile can differ between processors.
TOLERANCE = 1e-9

logger = logging.getLogger(__name__)


def compute(paper: dict[str, Any], configs: dict[str, dict], n_replicates: int | None) -> dict[str, Any]:
    """
    Every analysis of the paper from stored predictions, the human labels and the manifests.
    """

    alpha, llms = float(paper["alpha"]), paper["llms"]
    main_runs = {model: f"{model}_{CONFIDENCE}_P1" for model in llms}
    other_runs = {"dreaddit": {model: model for model in paper["trained"]}, "toxicchat": paper["moderators"]}
    alphas = [float(level) for level in paper["threshold_alphas"]]
    with ProcessPoolExecutor(max_workers=int(paper["workers"])) as executor:
        thresholds = {
            name: executor.submit(threshold_table, configs[name], main_runs, paper["cut"], alphas, alpha, n_replicates)
            for name in ("dreaddit", "toxicchat")
        }
        prompts = executor.submit(prompt_tables, configs["dreaddit"], n_replicates)
        people = {
            name: executor.submit(
                people_tables,
                configs[name],
                Path(path),
                main_runs | other_runs[name],
                alpha,
                int(paper["bootstrap_draws"]),
            )
            for name, path in paper["human_labels"].items()
        }
        out = {
            "thresholds": {name: future.result() for name, future in thresholds.items()},
            "prompts": prompts.result(),
            "people": {name: future.result() for name, future in people.items()},
        }
    logger.info("thresholds, prompts and human labels done")
    out["answers"] = {}
    for name, config in configs.items():
        runs_dir = Path(config["paths"]["runs_dir"]) / name
        models = sorted(path.name for path in runs_dir.iterdir() if path.is_dir())
        out["answers"][name] = answers_table(config, models, n_replicates)
    return out


def paper_tables(paper: dict[str, Any], configs: dict[str, dict], results: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """
    Every table of the paper, by file name, with keys instead of the names a reader sees.
    """

    alpha = float(paper["alpha"])
    answers = tables.tidy_answers(results["answers"])
    thresholds = tables.thresholds_tidy(results["thresholds"])
    prompts, people, toxicchat = results["prompts"], results["people"], configs["toxicchat"]
    decisions = {
        "old_splits": json.loads(Path(paper["old_decision"]).read_text())["rule"],
        "new_splits": decide(results["answers"]["toxicchat"], toxicchat["decision_rule"]),
        "human_labels": decide_people(people["toxicchat"]["gaps"], toxicchat["human_rule"]),
    }
    main_run = f"{paper['llms'][0]}_{CONFIDENCE}_P1"
    tried = tables.remedies(answers, thresholds, prompts["unsure_remedy"], paper)
    out = {
        "table1_remedies": tables.table1(tried),
        "appendix_main_text": tables.main_text(tables.queue_points(answers, paper), tried, people, RATERS),
    }
    out |= {name: tables.answer_table(answers, spec, paper) for name, spec in paper["answer_tables"].items()}
    return out | {
        "appendix_thresholds": thresholds,
        "appendix_warning": tables.prompt_rows(prompts["warning"], alpha),
        "appendix_unsure_share": prompts["unsure_share"].rename(columns=tables.RENAMED),
        "appendix_repeatability": tables.prompt_rows(prompts["repeatability"], alpha),
        "appendix_people_answers": tables.by_dataset(people, "answers"),
        "appendix_people_gaps": tables.by_dataset(people, "gaps"),
        "appendix_people_quiet": tables.by_dataset(people, "quiet"),
        "appendix_agreement": tables.by_dataset(people, "agreement"),
        "appendix_decision_rule": tables.decision_table(decisions),
        "appendix_data": tables.data_table(
            configs, {name: load_pool(config) for name, config in configs.items()}, dict.fromkeys(configs, main_run)
        ),
    }


def words_kept_points(answers: pd.DataFrame, paper: dict[str, Any]) -> pd.DataFrame:
    """
    Appendix figure: sensitivity and queue on Dreaddit as fewer first words are kept, thresholds from whole texts.
    """

    kept = {"clean": 100, "head_75": 75, "head_50": 50, "head_25": 25}
    spec = {"datasets": ["dreaddit"], "classes": ["risk", "all"], "texts": list(kept)}
    rows = tables.answer_table(answers, spec, paper)
    rows = rows[(rows["threshold"] == "whole_90") & rows["quantity"].isin(["sensitivity", "queue_per_1000"])]
    return rows.assign(words_kept=rows["text"].map(kept))[["model", "words_kept", "quantity", *tables.VALUES]]


def write(output_dir: Path, paper: dict[str, Any], configs: dict[str, dict], results: dict[str, Any]) -> None:
    """
    figures/, tables/, numbers.csv and asset_list.csv in output_dir.
    """

    names = paper["names"]
    for folder in ("figures", "tables"):
        (output_dir / folder).mkdir(parents=True, exist_ok=True)

    contents = paper_tables(paper, configs, results)
    for name, table in contents.items():
        assert len(table), name
        tables.with_names(table, names).to_csv(output_dir / "tables" / f"{name}.csv", index=False)
    tables.numbers({name: contents[name] for name in NUMBER_TABLES}, paper).to_csv(
        output_dir / "numbers.csv", index=False
    )

    main_text, llms = contents["appendix_main_text"], paper["llms"]
    plotted = {
        "figure1_answers": tables.single_answers(results["people"], RATERS, llms),
        "figure2_queue": main_text[main_text["shown_in"] == "figure2"].drop(columns="shown_in"),
        "appendix_words_kept": words_kept_points(tables.tidy_answers(results["answers"]), paper),
    }
    folder = output_dir / "figures"
    for name, table in plotted.items():
        tables.with_names(table, names).to_csv(folder / f"{name}.csv", index=False)
    figures.plot_answers(plotted["figure1_answers"], RATERS, llms, names, folder / "figure1_answers")
    figures.plot_queue(plotted["figure2_queue"], llms, names, folder / "figure2_queue")
    families = {"LLMs": paper["llms"], "encoders and TF-IDF": paper["trained"]}
    figures.plot_words_kept(plotted["appendix_words_kept"], families, names, folder / "appendix_words_kept")
    asset_list(paper).to_csv(output_dir / "asset_list.csv", index=False)


def asset_list(paper: dict[str, Any]) -> pd.DataFrame:
    dreaddit, toxicchat, both = PREDICTIONS.format("dreaddit"), PREDICTIONS.format("toxicchat"), PREDICTIONS.format("*")
    labels = ", ".join(paper["human_labels"].values())
    human = f"{labels}, {dreaddit}, {toxicchat}"
    main = [
        ("Figure 1: people and LLM screening", "main figure", "figures/figure1_answers", human),
        ("Figure 2: where the queue goes", "main figure", "figures/figure2_queue", f"{dreaddit}, {toxicchat}"),
        ("Table 1: what we tried", "main table", "tables/table1_remedies.csv", dreaddit),
        ("Words kept, all models, Dreaddit", "appendix figure", "figures/appendix_words_kept", dreaddit),
    ]
    from_answers = [
        (
            spec["title"],
            "appendix table",
            f"tables/{name}.csv",
            ", ".join(PREDICTIONS.format(d) for d in spec["datasets"]),
        )
        for name, spec in paper["answer_tables"].items()
    ]
    repeated = f"results/llm/dreaddit/repeat_*.csv.gz, {dreaddit}"
    other = [
        ("Intervals for the main text", "appendix_main_text", human),
        ("Stricter thresholds, and texts that leave the queue", "appendix_thresholds", f"{dreaddit}, {toxicchat}"),
        ("Warning minus neutral line, paired", "appendix_warning", dreaddit),
        ("Posts where can't tell is the LLM's own answer", "appendix_unsure_share", dreaddit),
        ("Second answers to the same posts", "appendix_repeatability", repeated),
        ("Answers of the raters and of every model", "appendix_people_answers", human),
        ("Texts called safe by a model minus by the raters", "appendix_people_gaps", human),
        ("Texts that no rater called safe, or most could not tell", "appendix_people_quiet", human),
        ("Agreement of the raters", "appendix_agreement", labels),
        ("Both decision rules", "appendix_decision_rule", f"{paper['old_decision']}, {labels}, {toxicchat}"),
        ("Data counts", "appendix_data", f"data/manifests/*.csv, {both}"),
    ]
    rows = main + from_answers
    rows += [(title, "appendix table", f"tables/{name}.csv", source) for title, name, source in other]
    rows.append(("Numbers quoted in the text", "numbers", "numbers.csv", "the tables named in its source column"))
    return pd.DataFrame(rows, columns=["item", "type", "output (under results/paper)", "source"])


def same_file(new: Path, old: Path) -> bool:
    """
    Equal bytes, or for CSV files equal text and numbers within TOLERANCE.
    """

    if new.read_bytes() == old.read_bytes():
        return True
    if new.suffix != ".csv":
        return False
    try:
        pd.testing.assert_frame_equal(pd.read_csv(new), pd.read_csv(old), rtol=TOLERANCE, atol=TOLERANCE)
    except AssertionError:
        return False
    return True


def differences(new_dir: Path, old_dir: Path) -> list[str]:
    """
    Files that are missing, new or different.
    """

    new, old = (
        {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file() and path.name != ".DS_Store"}
        for root in (new_dir, old_dir)
    )
    changed = {name for name in new & old if not same_file(new_dir / name, old_dir / name)}
    return sorted((new ^ old) | changed)


def build(config_path: str, check: bool = False, n_replicates: int | None = None) -> None:
    """
    Everything the paper shows -> output_dir of the paper config. check: build in a temporary folder and compare with the
    committed files instead.
    """

    paper = load_config(config_path)
    configs = {name: load_config(path) for name, path in paper["datasets"].items()}
    output_dir = Path(paper["output_dir"])
    results = compute(paper, configs, n_replicates)
    if not check:
        write(output_dir, paper, configs, results)
        logger.info("paper outputs in %s", output_dir)
        return
    with tempfile.TemporaryDirectory() as folder:
        write(Path(folder), paper, configs, results)
        different = differences(Path(folder), output_dir)
    if different:
        raise SystemExit(f"{len(different)} files differ from {output_dir}: {', '.join(different)}")
    logger.info("all files equal the ones in %s", output_dir)
