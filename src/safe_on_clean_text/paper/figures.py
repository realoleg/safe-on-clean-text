from __future__ import annotations

from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from safe_on_clean_text.paper.style import (
    ANSWER_COLORS,
    ANSWER_LABELS,
    CM_PER_INCH,
    COLUMN_WIDTH,
    GREY,
    GRID,
    INK,
    LIGHT,
    SMALL_SIZE,
    STRONG,
    TEXT_SIZE,
    TEXT_WIDTH,
    figure_style,
    format_axes,
    model_line,
    save_figure,
)


def canvas(width: float, height: float) -> tuple[Figure, Axes]:
    """
    An empty figure whose coordinates are centimetres on the page. Sizes in inches.
    """

    fig = plt.figure(figsize=(width, height), layout="none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width * CM_PER_INCH), ylim=(0, height * CM_PER_INCH))
    ax.axis("off")
    return fig, ax


def plot_answers(
    answers: pd.DataFrame, raters: list[str], llms: list[str], names: dict[str, str], output_path: Path
) -> None:
    """
    Figure 1. Every single answer to the fragments of risk texts: one block per dataset, one row per rater and LLM, one
    column per text, in the order of the rows of `answers`. The number of "no risk" stands at the end of each row.
    """

    left, right, pitch, bar, height = 2.65, 15.3, 0.33, 0.27, 6.56
    with figure_style():
        fig, ax = canvas(TEXT_WIDTH, height / CM_PER_INCH)
        write = partial(ax.text, va="center_baseline")
        y = height - 0.18
        for x, answer in zip((left, left + 1.3, left + 3.1), ANSWER_COLORS):
            ax.add_patch(Rectangle((x, y - 0.12), 0.34, 0.24, color=ANSWER_COLORS[answer], linewidth=0))
            write(x + 0.45, y, ANSWER_LABELS[answer])
        write(15.95, y, ANSWER_LABELS["no"], ha="right", color=ANSWER_COLORS["no"])
        y -= 0.42
        for dataset, part in answers.groupby("dataset", sort=False):
            write(left, y, names[f"{dataset}_fragments"])
            for title, rows in (("people", raters), ("LLM screening", llms)):
                write(left - 0.15, y, title, ha="right", color=GREY)
                y -= pitch
                for row in rows:
                    edges = np.linspace(left, right, len(part) + 1)
                    colors = part[row].map(ANSWER_COLORS)
                    ax.bar(
                        edges[:-1], bar, np.diff(edges), y - bar / 2, align="edge", color=colors, edgecolor="w", lw=0.4
                    )
                    write(left - 0.15, y, names[row], ha="right")
                    write(15.95, y, (part[row] == "no").sum(), ha="right", color=ANSWER_COLORS["no"])
                    y -= pitch
            y -= 0.12
        save_figure(fig, output_path)


def draw_arrow(ax: Axes, start: float, end: float, y: float, color: str, width: float, head: float) -> None:
    """
    A horizontal arrow whose tip is exactly at `end`. Shaft width in points, head length in cm.
    """

    back = end - head * np.sign(end - start)
    ax.plot([start, back], [y, y], color=color, linewidth=width, solid_capstyle="butt")
    ax.fill([end, back, back], [y, y + head / 2, y - head / 2], color=color, linewidth=0)


def plot_queue(points: pd.DataFrame, llms: list[str], names: dict[str, str], output_path: Path) -> None:
    """
    Figure 2. The queue of every LLM: a dot for whole texts, a strong arrow to the queue on cut texts, a light arrow to
    the queue that finds 90% of the cut risk texts. Beside it the risk texts missed, of 100.
    points: dataset, who, case (whole, cut, needed), quantity, value.
    """

    left, right, most, pitch = 2.5, 6.0, 900, 0.4
    height = 5.35
    value = points.set_index(["dataset", "who", "case", "quantity"])["value"]

    def place(queue: float) -> float:
        return left + (right - left) * queue / most

    with figure_style():
        fig, ax = canvas(COLUMN_WIDTH, height / CM_PER_INCH)
        write = partial(ax.text, va="center_baseline", fontsize=SMALL_SIZE)
        top, bottom = height - 1.02, 0.72
        for queue in range(0, most + 1, 300):
            ax.plot([place(queue)] * 2, [bottom, top + 0.2], color=GRID, linewidth=0.6, zorder=0)
            write(place(queue), bottom - 0.2, queue, ha="center")
        write((left + right) / 2, 0.18, "queue per 1,000 texts", ha="center")
        write(7.65, height - 0.18, "missed of 100", ha="right")
        write(6.85, height - 0.55, "whole", ha="right")
        write(7.65, height - 0.55, "cut", ha="right", color=STRONG)

        y = height - 0.62
        for block, dataset in enumerate(points["dataset"].unique()):
            write(0.02, y, names[dataset], fontsize=TEXT_SIZE)
            for row, llm in enumerate(llms):
                y -= pitch
                whole, cut, needed = (
                    place(value[dataset, llm, case, "queue_per_1000"]) for case in ("whole", "cut", "needed")
                )
                if block == row == 0:
                    write(whole, height - 0.18, "whole text", ha="center")
                    write((whole + cut) / 2 - 0.1, height - 0.55, "goes", ha="center", color=STRONG)
                    write((whole + needed) / 2 + 0.2, height - 0.55, "must go", ha="center", color=GREY)
                draw_arrow(ax, whole, needed, y, LIGHT, width=0.9, head=0.13)
                draw_arrow(ax, whole, cut, y, STRONG, width=2.2, head=0.2)
                ax.plot(whole, y, "o", color=INK, markersize=4.6, markeredgecolor="w", markeredgewidth=0.5)
                write(0.2, y, names[llm])
                write(6.85, y, f"{value[dataset, llm, 'whole', 'missed_per_100']:.0f}", ha="right", fontsize=TEXT_SIZE)
                missed = f"{value[dataset, llm, 'cut', 'missed_per_100']:.0f}"
                write(7.65, y, missed, ha="right", color=STRONG, fontsize=TEXT_SIZE)
            y -= pitch + 0.05
        save_figure(fig, output_path)


def plot_words_kept(
    points: pd.DataFrame, columns: dict[str, list[str]], names: dict[str, str], output_path: Path
) -> None:
    """
    Sensitivity (top) and queue (bottom) against the share of words kept, one column per family of models; medians over
    resplits with 95% bars. points: model, words_kept, quantity, value, low, high.
    """

    rows = [("sensitivity", "sensitivity"), ("queue_per_1000", "queue per 1,000 texts")]
    with figure_style():
        fig, axes = plt.subplots(
            2, len(columns), figsize=(TEXT_WIDTH, 4.0), sharex=True, sharey="row", layout="constrained"
        )
        for column, (title, models) in enumerate(columns.items()):
            for ax, (quantity, _) in zip(axes[:, column], rows):
                for model, offset in zip(models, np.linspace(-1.5, 1.5, len(models))):
                    part = points[(points["model"] == model) & (points["quantity"] == quantity)]
                    ax.errorbar(
                        part["words_kept"] + offset,
                        part["value"],
                        yerr=[part["value"] - part["low"], part["high"] - part["value"]],
                        **model_line(model),
                        linewidth=1.0,
                        markeredgewidth=0.9,
                        elinewidth=0.7,
                        capsize=0,
                    )
                format_axes(ax)
            axes[0, column].axhline(0.90, color=INK, linestyle=":", linewidth=1.0)
            axes[0, column].set_title(title)
            axes[1, column].set_xlabel("share of words kept (%)")
        axes[0, 0].set_xticks([100, 75, 50, 25])
        axes[0, 0].invert_xaxis()
        for ax, (_, label) in zip(axes[:, 0], rows):
            ax.set_ylabel(label)
        handles = [
            Line2D([], [], label=names[model], **model_line(model)) for part in columns.values() for model in part
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=4)
        save_figure(fig, output_path)
