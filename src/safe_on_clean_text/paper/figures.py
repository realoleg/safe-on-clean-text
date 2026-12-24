from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

BACKGROUND = "#ffffff"
EC_DAY = ["#02692b", "#dd8e00", "#723f93", "#db5683", "#4e88cb"]
LIGHT_GREY = "#D9D9D9"
DARK_GREY = "#4A4A4A"
MUTED_RED = "#b4534b"
# Figures are drawn at their printed size and saved at exactly that size, so the font sizes below are the printed sizes.
# Text width of acl.sty: A4 with 2.5 cm margins. Text is Computer Modern (cmr10 + mathtext "cm");
# cmr10 has the TeX OT1 layout, so plain strings must avoid < > { } _ | \ " and non-ASCII characters: use mathtext.
CM_PER_INCH = 2.54
TEXT_WIDTH = 16.0 / CM_PER_INCH

# Colour, line style and marker of every model. Encoders and TF-IDF: solid lines, filled markers. LLMs: dashed, open.
# The marker shape tells the models apart in grey print.
MODEL_STYLES = {
    "tfidf_logreg": (EC_DAY[2], "-", "s"),
    "distilbert": (EC_DAY[0], "-", "^"),
    "roberta": (EC_DAY[1], "-", "o"),
    "mentalroberta": (EC_DAY[3], "-", "D"),
    "qwen": (EC_DAY[1], "--", "o"),
    "gemma": (EC_DAY[2], "--", "s"),
    "gpt": (EC_DAY[0], "--", "^"),
    "deepseek": (EC_DAY[4], "--", "D"),
}


@contextmanager
def figure_style() -> Iterator[None]:
    with plt.rc_context(
        {
            "figure.dpi": 140,
            "figure.facecolor": BACKGROUND,
            "figure.constrained_layout.use": True,
            "axes.facecolor": BACKGROUND,
            "savefig.dpi": 300,
            "font.family": "serif",
            "font.serif": ["cmr10"],
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.titlepad": 4,
            "axes.labelsize": 9,
            "axes.edgecolor": DARK_GREY,
            "axes.linewidth": 0.8,
            "axes.labelcolor": DARK_GREY,
            "axes.titlecolor": DARK_GREY,
            "xtick.color": DARK_GREY,
            "ytick.color": DARK_GREY,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.frameon": False,
            "legend.borderpad": 0.4,
            "legend.labelspacing": 0.35,
            "legend.handlelength": 1.8,
            "legend.handletextpad": 0.6,
            "grid.color": LIGHT_GREY,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
        }
    ):
        yield


def apply_common_axis_format(ax: Axes) -> None:
    ax.minorticks_on()
    ax.grid(True, which="major", alpha=0.9)
    ax.grid(True, which="minor", alpha=0.25, linewidth=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_figure(fig: Figure, output_path: Path) -> None:
    """
    PDF and PNG of exactly the figure size (no tight bounding box). The PDF has no creation date, so rebuilding gives
    identical files.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(output_path.with_suffix(".png"))
    plt.close(fig)


def draw_marker(ax: Axes, x: float, y: float, model: str, size: float, **settings) -> None:
    color, line, marker = MODEL_STYLES[model]
    ax.plot(
        x,
        y,
        marker=marker,
        markersize=size,
        color=color,
        markerfacecolor=color if line == "-" else BACKGROUND,
        linestyle="none",
        **settings,
    )


def draw_arrow(ax: Axes, start: np.ndarray, end: np.ndarray, model: str) -> None:
    """
    Shaft in the model's line style; the head is drawn solid on a vanishing last piece of the shaft.
    """

    color, line, _ = MODEL_STYLES[model]
    ax.plot([start[0], end[0]], [start[1], end[1]], color=color, linestyle=line, linewidth=1.1)
    ax.annotate(
        "",
        xy=end,
        xytext=end - 1e-3 * (end - start),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.5,head_width=0.22",
            "color": color,
            "linewidth": 1.1,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 9,
        },
    )


def raise_overlaps(x: np.ndarray, gap: float) -> np.ndarray:
    """
    Row (0, 1, ...) of every marker so that markers of one row are at least `gap` apart.
    """

    rows = np.zeros(len(x), dtype=int)
    placed: list[int] = []
    for i in np.argsort(x, kind="stable"):
        while any(rows[j] == rows[i] and abs(x[j] - x[i]) < gap for j in placed):
            rows[i] += 1
        placed.append(i)
    return rows


def plot_wrong_way(points: pd.DataFrame, names: dict[str, str], output_path: Path) -> None:
    """
    Figure 1. Sensitivity against the queue, one panel per dataset. Per LLM an arrow from whole texts to cut texts, and
    the queue that keeps the promise on cut texts (calibration on the same cut), as a target on the 0.90 line. Targets
    that would overlap are moved up.
    points: dataset, model, point (whole, cut, needed), queue, sensitivity.
    """

    datasets, models = list(points["dataset"].unique()), list(points["model"].unique())
    place = points.set_index(["dataset", "model", "point"])[["queue", "sensitivity"]]
    with figure_style():
        fig, axes = plt.subplots(1, len(datasets), figsize=(TEXT_WIDTH, 2.6), sharex=True, sharey=True)
        for ax, dataset in zip(axes, datasets):
            ax.axhline(0.90, color=DARK_GREY, linestyle=":", linewidth=1.0)
            needed = np.array([place.loc[(dataset, model, "needed")].to_numpy() for model in models])
            needed[:, 1] += 0.045 * raise_overlaps(needed[:, 0], gap=33)
            for model, target in zip(models, needed):
                start, end = (place.loc[(dataset, model, point)].to_numpy() for point in ("whole", "cut"))
                draw_arrow(ax, start, end, model)
                draw_marker(ax, *start, model, 3.5, markeredgewidth=0.9)
                draw_marker(ax, *target, model, 5.5, markeredgewidth=1.1)
                ax.plot(*target, marker=".", markersize=1.5, color=MODEL_STYLES[model][0])
            labels = [
                (place.loc[(dataset, slice(None), "whole"), "queue"].mean(), 0.945, "whole text", "center", DARK_GREY),
                (
                    place.loc[(dataset, slice(None), "cut"), "queue"].max() + 25,
                    0.42,
                    "first 25% of the text",
                    "left",
                    DARK_GREY,
                ),
                (needed[:, 0].mean(), 0.80, "queue needed\nto find 90%\nin the first 25%", "center", MUTED_RED),
            ]
            for x, y, text, ha, color in labels:
                ax.text(x, y, text, ha=ha, va="center", fontsize=8.5, color=color)
            ax.set_title(names[dataset])
            ax.set_xlabel("queue per 1,000 texts")
            apply_common_axis_format(ax)
        axes[0].set_xlim(0, 900)
        axes[0].set_ylim(0.3, 1.0)
        axes[0].set_ylabel("sensitivity")
        fig.legend(handles=[model_handle(model, names) for model in models], loc="outside lower center", ncol=4)
        save_figure(fig, output_path)


def model_handle(model: str, names: dict[str, str]) -> Line2D:
    color, line, marker = MODEL_STYLES[model]
    face = color if line == "-" else BACKGROUND
    return Line2D(
        [], [], color=color, linestyle=line, marker=marker, markersize=3.5, markerfacecolor=face, label=names[model]
    )


def plot_words_kept(
    points: pd.DataFrame, columns: dict[str, list[str]], names: dict[str, str], output_path: Path
) -> None:
    """
    Sensitivity (top) and queue (bottom) against the share of words kept, one column per family of models; medians over
    resplits with 95% bars. points: model, words_kept, quantity, value, low, high.
    """

    rows = [("sensitivity", "sensitivity"), ("queue_per_1000", "queue per 1,000 texts")]
    with figure_style():
        fig, axes = plt.subplots(2, len(columns), figsize=(TEXT_WIDTH, 4.0), sharex=True, sharey="row")
        for column, (title, models) in enumerate(columns.items()):
            for ax, (quantity, _) in zip(axes[:, column], rows):
                for model, offset in zip(models, np.linspace(-1.5, 1.5, len(models))):
                    color, line, marker = MODEL_STYLES[model]
                    part = points[(points["model"] == model) & (points["quantity"] == quantity)]
                    ax.errorbar(
                        part["words_kept"] + offset,
                        part["value"],
                        yerr=[part["value"] - part["low"], part["high"] - part["value"]],
                        color=color,
                        linestyle=line,
                        linewidth=1.0,
                        marker=marker,
                        markersize=3.5,
                        markerfacecolor=color if line == "-" else BACKGROUND,
                        markeredgewidth=0.9,
                        elinewidth=0.7,
                        capsize=0,
                    )
                apply_common_axis_format(ax)
            axes[0, column].axhline(0.90, color=DARK_GREY, linestyle=":", linewidth=1.0)
            axes[0, column].set_title(title)
            axes[1, column].set_xlabel("share of words kept (%)")
        axes[0, 0].set_xticks([100, 75, 50, 25])
        axes[0, 0].invert_xaxis()
        for ax, (_, label) in zip(axes[:, 0], rows):
            ax.set_ylabel(label)
        handles = [model_handle(model, names) for models in columns.values() for model in models]
        fig.legend(handles=handles, loc="outside lower center", ncol=4)
        save_figure(fig, output_path)
