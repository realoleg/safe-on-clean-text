"""
Command line of the study: `safe-on-clean-text <command>` (also `python -m safe_on_clean_text.cli <command>`).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from dotenv import load_dotenv

from safe_on_clean_text.config import load_config

DREADDIT = "configs/dreaddit.yaml"
SDCNL = "configs/sdcnl.yaml"
TOXICCHAT = "configs/toxicchat.yaml"
PAPER = "configs/paper.yaml"

logger = logging.getLogger(__name__)


def prepare(config_paths: list[str]) -> None:
    from safe_on_clean_text.data import dreaddit, sdcnl, toxicchat
    from safe_on_clean_text.data.conditions import build_conditions, build_extra_texts
    from safe_on_clean_text.data.manifest import write_manifest

    # Each dataset has its own source and split procedure.
    datasets = {"dreaddit": dreaddit, "sdcnl": sdcnl, "toxicchat": toxicchat}
    for path in config_paths:
        config = load_config(path)
        datasets[config["data"]["name"]].prepare(config)
        build_conditions(config)
        if "extra_texts" in config:
            build_extra_texts(config)
        write_manifest(config)


def report(args: argparse.Namespace) -> None:
    from safe_on_clean_text.reliability import reliability_report

    table = reliability_report(args.predictions, args.output_dir, args.config, args.methods, args.n_replicates)
    main_alpha = 0.1 if 0.1 in set(table["alpha"]) else table["alpha"].min()
    view = table[table["alpha"] == main_alpha].pivot_table(
        index=["condition", "method"], columns="metric", values="value", sort=False
    )
    print(
        f"alpha = {main_alpha}; medians over resplits (c1_below_band = share of resplits below the c1 reference band):"
    )
    print(view.round(4).to_string())


def answers(args: argparse.Namespace) -> None:
    from safe_on_clean_text.evaluation.answers import answers_table, decide
    from safe_on_clean_text.provenance import commit_hash, save_json, timestamp

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    config = load_config(args.config)
    runs_dir = Path(config["paths"]["runs_dir"]) / config["data"]["name"]
    models = args.models or sorted(path.name for path in runs_dir.iterdir() if path.is_dir())
    table = answers_table(config, models, args.n_replicates)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "answers.csv", index=False)
    meta = {
        "dataset": config["data"]["name"],
        "group_column": config["evaluation"]["group_column"],
        "n_replicates": args.n_replicates or config["evaluation"]["n_replicates"],
        "commit": commit_hash(),
        "created_at": timestamp(),
    }
    rule = config.get("decision_rule")
    if rule and set(rule["models"]) <= set(models):
        decision = {"rule": decide(table, rule), "empty_counts_as_both": decide(table, rule, both="both_or_empty")}
        save_json({**meta, **decision}, output_dir / "decision.json")
        logger.info("the finding replicates: %s", decision["rule"]["replicates"])
    logger.info("%d rows for %d models in %s", len(table), len(models), output_dir)


def prompts(args: argparse.Namespace) -> None:
    from safe_on_clean_text.evaluation.prompts import prompt_tables

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in prompt_tables(load_config(args.config), args.n_replicates).items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
        logger.info("%d rows in %s", len(table), output_dir / f"{name}.csv")


def paper(args: argparse.Namespace) -> None:
    from safe_on_clean_text.paper.build import build

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)  # a line per table of every embedded font
    build(args.config, args.check, args.n_replicates)


def train(args: argparse.Namespace) -> None:
    from safe_on_clean_text.models import baselines, encoders

    if args.target == "baselines":
        baselines.train(load_config(args.config))
    elif args.target == "encoders":
        encoders.train_all(args.config, args.models, args.seeds)
    else:  # one unguarded run, used as the child process of `encoders`
        encoders.train_run(load_config(args.config), args.model, args.seed)


def llm(args: argparse.Namespace) -> None:
    from safe_on_clean_text.models.llm import export, preflight, run

    if args.action == "run":
        run.run_model(args.config, args.model, args.worker)
    elif args.action == "export":
        export.export(load_config(args.config))
    elif args.action == "repeat":
        export.repeat(load_config(args.config), args.model)
    else:
        preflight.run_preflight(args.config, args.models, args.worker)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="safe-on-clean-text", description=__doc__.strip())
    commands = root.add_subparsers(dest="command", required=True)

    def with_config(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--config", default=DREADDIT, help=f"Dataset config (default {DREADDIT}).")

    prepare_parser = commands.add_parser("prepare", help="Download and split the datasets; build the degraded texts.")
    prepare_parser.add_argument("--config", help="Only this dataset config (default: all three).")

    report_parser = commands.add_parser("report", help="Reliability report of one predictions file.")
    report_parser.add_argument("predictions", help="Predictions CSV(.gz) in the run-folder format.")
    report_parser.add_argument(
        "--output-dir", required=True, help="Folder for long.parquet, summary.csv and report.csv."
    )
    with_config(report_parser)
    report_parser.add_argument(
        "--methods",
        nargs="+",
        choices=["M0", "M1", "M3"],
        help="Conformal methods (default: all).",
    )
    report_parser.add_argument("--n-replicates", type=int, help="Grouped resplits (default from the config).")

    answers_parser = commands.add_parser(
        "answers", help="Answers, sensitivity, queue and AUROC of stored runs; the decision rule if the config has one."
    )
    with_config(answers_parser)
    answers_parser.add_argument("--output-dir", required=True, help="Folder for answers.csv and decision.json.")
    answers_parser.add_argument("--models", nargs="+", help="Run folders (default: all of the dataset).")
    answers_parser.add_argument("--n-replicates", type=int, help="Grouped resplits (default from the config).")

    prompts_parser = commands.add_parser(
        "prompts", help='The warning, "Can\'t tell" and repeated answers of the stored LLM runs.'
    )
    with_config(prompts_parser)
    prompts_parser.add_argument("--output-dir", required=True, help="Folder for the tables.")
    prompts_parser.add_argument("--n-replicates", type=int, help="Grouped resplits (default from the config).")

    paper_parser = commands.add_parser(
        "paper", help="Every number, table and figure of the paper from stored predictions; no texts needed."
    )
    paper_parser.add_argument("--config", default=PAPER, help=f"Paper config (default {PAPER}).")
    paper_parser.add_argument("--check", action="store_true", help="Rebuild and compare with the committed files.")
    paper_parser.add_argument("--n-replicates", type=int, help="Grouped resplits (default from the dataset configs).")

    train_parser = commands.add_parser("train", help="Train the TF-IDF baseline or the encoders.")
    # encoder-run (one unguarded run, the child process of `encoders`) is left out of the listing.
    targets = train_parser.add_subparsers(dest="target", required=True, metavar="{baselines,encoders}")
    with_config(targets.add_parser("baselines", help="TF-IDF + LogReg (C on validation)."))
    encoders_parser = targets.add_parser(
        "encoders", help="Encoder runs under the Metal guard; complete runs are skipped."
    )
    with_config(encoders_parser)
    encoders_parser.add_argument(
        "--models",
        nargs="+",
        help="Encoder keys, e.g. distilbert roberta mentalroberta (default: all of encoders.models).",
    )
    encoders_parser.add_argument("--seeds", nargs="+", type=int, help="Seeds (default: encoders.seeds).")
    run_parser = targets.add_parser("encoder-run")
    with_config(run_parser)
    run_parser.add_argument("--model", required=True)
    run_parser.add_argument("--seed", type=int, required=True)

    llm_parser = commands.add_parser(
        "llm", help="Zero-shot LLMs: answer from the cache or the model, export, preflight."
    )
    actions = llm_parser.add_subparsers(dest="action", required=True)
    llm_run = actions.add_parser("run", help="Answer the run plan of one LLM (resumable; cached answers make no call).")
    with_config(llm_run)
    llm_run.add_argument("--model", required=True, help="LLM to run (one of the config's llm.models).")
    llm_run.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    with_config(actions.add_parser("export", help="Cached answers -> run folders (no model calls)."))
    llm_repeat = actions.add_parser("repeat", help="Second answers of an API model for a sample of the pool.")
    with_config(llm_repeat)
    llm_repeat.add_argument("--model", required=True)
    llm_preflight = actions.add_parser("preflight", help="Answer mass check on validation examples.")
    with_config(llm_preflight)
    llm_preflight.add_argument("--models", nargs="+", help="LLMs to check (default: the config's llm.models).")
    llm_preflight.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return root


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    args = parser().parse_args(argv)
    if args.command == "prepare":
        prepare([args.config] if args.config else [DREADDIT, SDCNL, TOXICCHAT])
    elif args.command == "report":
        report(args)
    elif args.command == "answers":
        answers(args)
    elif args.command == "prompts":
        prompts(args)
    elif args.command == "paper":
        paper(args)
    elif args.command == "train":
        train(args)
    else:
        llm(args)


if __name__ == "__main__":
    main()
