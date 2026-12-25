from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import MultipleLocator

from safe_on_clean_text.paper.style import (
    ANSWER_COLORS,
    ANSWER_LABELS,
    CHAMPAGNE,
    CM_PER_INCH,
    COLUMN_WIDTH,
    GREY,
    INK,
    LILAC,
    MAJOR_GRID,
    MINOR_GRID,
    PLATE,
    SMALL_SIZE,
    TEXT_SIZE,
    TEXT_WIDTH,
    figure_style,
    model_line,
    save_figure,
)


def canvas(width: float, height: float) -> tuple[Figure, Axes, Callable]:
    """
    An empty figure whose coordinates are centimetres on the page, and the function that writes on it.
    """

    fig = plt.figure(figsize=(width / CM_PER_INCH, height / CM_PER_INCH))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    return fig, ax, partial(ax.text, va="center_baseline", fontsize=SMALL_SIZE)


def draw_heading(ax: Axes, y: float, heading: str, height: float, pad: float) -> None:
    """
    A dataset name on a plate at the left edge. The plate ends `pad` after the text.
    """

    text = ax.text(0.2, y, heading, va="center_baseline", fontsize=TEXT_SIZE)
    end = ax.transData.inverted().transform(text.get_window_extent())[1, 0]
    corners = "round,pad=0,rounding_size=0.23"
    ax.add_patch(FancyBboxPatch((0.02, y - height / 2), end + pad - 0.02, height, boxstyle=corners, zorder=0, **PLATE))


def plot_answers(
    answers: pd.DataFrame, raters: list[str], llms: list[str], names: dict[str, str], output_path: Path
) -> None:
    """
    Figure 1. Every single answer to the fragments of risk texts: one block per dataset, one row per rater and LLM, one
    column per text, in the order of the rows of `answers`. The number of "no risk" stands at the end of each row.
    """

    left, right, count_x, height = 2.6, 14.75, 15.8, 9.3
    with figure_style():
        fig, ax, write = canvas(TEXT_WIDTH, height)
        y = height - 0.26
        for dataset, part in answers.groupby("dataset", sort=False):
            draw_heading(ax, y, names[f"{dataset}_fragments"], height=0.48, pad=0.2)
            y -= 0.56
            write(count_x, y, ANSWER_LABELS["no"], ha="right", color=ANSWER_COLORS["no"])
            cell = (right - left) / len(part)
            for title, rows in (("people", raters), ("LLM screening", llms)):
                write(0.05, y, title, color=GREY)
                y -= 0.36
                for row in rows:
                    write(0.25, y, names[row])
                    starts, colors = left + cell * np.arange(len(part)), part[row].map(ANSWER_COLORS)
                    ax.bar(starts, 0.24, cell, y - 0.12, align="edge", color=colors, edgecolor="w", linewidth=0.4)
                    count = (part[row] == "no").sum()
                    write(count_x, y, count, ha="right", color=ANSWER_COLORS["no"], fontsize=TEXT_SIZE)
                    y -= 0.31
                y -= 0.26
            y -= 0.46
        for x, answer in zip((6.2, 7.7, 9.75), ANSWER_COLORS):
            ax.add_patch(Rectangle((x, 0.15), 0.36, 0.26, facecolor=ANSWER_COLORS[answer], linewidth=0))
            write(x + 0.52, 0.28, ANSWER_LABELS[answer])
        save_figure(fig, output_path)


def draw_arrow(ax: Axes, start: float, end: float, y: float, color: str) -> None:
    """
    A horizontal arrow whose tip is exactly at `end`.
    """

    head = 0.16
    back = end - head * np.sign(end - start)
    ax.plot([start, back], [y, y], color=color, linewidth=1.5, solid_capstyle="butt", zorder=3)
    ax.fill([end, back, back], [y, y + 0.48 * head, y - 0.48 * head], color=color, linewidth=0, zorder=3)


def draw_dot(ax: Axes, x: float, y: float) -> None:
    ax.plot(x, y, "o", color=INK, markersize=4.4, markeredgecolor="w", markeredgewidth=0.6, zorder=4)


def plot_queue(points: pd.DataFrame, llms: list[str], names: dict[str, str], output_path: Path) -> None:
    """
    Figure 2. The queue of every LLM: a dot for whole texts, an arrow to the queue on cut texts, and one to the queue
    that finds 90% of the cut risk texts. Beside it the risk texts missed, of 100. Every dataset has its own grid.
    points: dataset, who, case (whole, cut, needed), quantity, value.
    """

    height, missed_x = 6.58, 6.86
    value = points.set_index(["dataset", "who", "case", "quantity"])["value"]

    def place(queue: float) -> float:
        return 2.55 + 2.8 * queue / 900

    with figure_style():
        fig, ax, write = canvas(COLUMN_WIDTH, height)
        for dataset, first in zip(points["dataset"].unique(), (5.76, 2.7)):
            draw_heading(ax, first + 0.56, names[dataset], height=0.45, pad=0.18)
            rows = first - 0.34 * np.arange(len(llms))
            top, bottom = rows[0] + 0.24, rows[-1] - 0.24
            for queue in range(0, 901, 100):
                look = MINOR_GRID | {"alpha": 0.45} if queue % 300 else MAJOR_GRID
                ax.plot([place(queue)] * 2, [bottom, top], zorder=0, **look)
            for queue in range(0, 901, 300):
                write(place(queue), bottom - 0.24, queue, ha="center")
            for y, llm in zip(rows, llms):
                ax.plot([place(0), place(900)], [y, y], alpha=0.45, zorder=0, **MINOR_GRID)
                whole, cut, needed = (
                    place(value[dataset, llm, case, "queue_per_1000"]) for case in ("whole", "cut", "needed")
                )
                draw_arrow(ax, whole, needed, y, CHAMPAGNE)
                draw_arrow(ax, whole, cut, y, LILAC)
                draw_dot(ax, whole, y)
                write(0.3, y, names[llm])
                write(missed_x, y, "\u2192", ha="center", color=GREY)
                for case, end, color in (("whole", -0.3, INK), ("cut", 0.6, LILAC)):
                    missed = f"{value[dataset, llm, case, 'missed_per_100']:.0f}"
                    write(missed_x + end, y, missed, ha="right", color=color, fontsize=TEXT_SIZE)
            write(missed_x - 0.75, bottom - 0.24, "whole")
            write(missed_x + 0.17, bottom - 0.24, "\u2192", ha="center", color=GREY)
            write(missed_x + 0.41, bottom - 0.24, "cut", color=LILAC)
        write(place(450), 0.8, "queue per 1,000 texts", ha="center")
        write(missed_x, 0.8, "missed of 100", ha="center")

        y = 0.22
        draw_dot(ax, 1.53, y)
        write(1.69, y, "whole text")
        draw_arrow(ax, 3.7, 3.28, y, LILAC)
        write(3.82, y, "goes")
        draw_arrow(ax, 4.75, 5.17, y, CHAMPAGNE)
        write(5.29, y, "must go")
        save_figure(fig, output_path)


def plot_words_kept(
    points: pd.DataFrame, families: dict[str, list[str]], names: dict[str, str], output_path: Path
) -> None:
    """
    Sensitivity (top) and queue (bottom) against the share of words kept, one column per family of models; medians over
    resplits with 95% bars. points: model, words_kept, quantity, value, low, high.
    """

    height, panel_width, panel_height = 11.75, 6.7, 4.0
    # quantity, label, bottom of the panels, limits, major ticks, distance of the minor ticks
    rows = [
        ("sensitivity", "sensitivity", 7.05, (0.28, 0.98), [0.3, 0.5, 0.7, 0.9], 0.05),
        ("queue_per_1000", "queue per 1,000 texts", 2.55, (0, 650), [0, 200, 400, 600], 50),
    ]
    with figure_style():
        fig, page, write = canvas(TEXT_WIDTH, height)
        # Measured, because the macOS backend cuts a figure to whole pixels.
        size = np.tile(fig.get_size_inches() * CM_PER_INCH, 2)
        for family, (left, (title, models)) in enumerate(zip((1.65, 9.15), families.items())):
            middle = left + panel_width / 2
            write(middle, height - 0.3, title, ha="center", fontsize=TEXT_SIZE)
            write(middle, 1.6, "share of words kept (%)", ha="center", fontsize=TEXT_SIZE)
            for quantity, label, bottom, limits, ticks, step in rows:
                position = np.array([left, bottom, panel_width, panel_height]) / size
                ax = fig.add_axes(position, xlim=(110, 15), ylim=limits, xticks=[100, 75, 50, 25], yticks=ticks)
                ax.xaxis.set_minor_locator(MultipleLocator(5))
                ax.yaxis.set_minor_locator(MultipleLocator(step))
                ax.grid(which="major", **MAJOR_GRID)
                ax.grid(which="minor", alpha=0.5, **MINOR_GRID)
                ax.tick_params(labelleft=family == 0, labelbottom=quantity == "queue_per_1000")
                if family == 0:
                    x, y = np.array([0.45, bottom + panel_height / 2]) / size[:2]
                    fig.text(x, y, label, rotation=90, ha="center", va="center", fontsize=TEXT_SIZE)
                if quantity == "sensitivity":
                    ax.axhline(0.9, color=INK, linestyle=(0, (1, 1.6)), linewidth=1.0, zorder=1.5)
                for index, model in enumerate(models):
                    part = points[(points["model"] == model) & (points["quantity"] == quantity)]
                    look, x = model_line(family, index), part["words_kept"] + 4.6 * (1.5 - index)
                    ax.vlines(x, part["low"], part["high"], color=look["color"], linewidth=0.8, alpha=0.8, zorder=2)
                    ax.plot(x, part["value"], zorder=3, **look)
            for index, model in enumerate(models):
                look, x, y = model_line(family, index), middle - 2.46 + 2.75 * (index // 2), 0.77 - 0.42 * (index % 2)
                page.plot([x - 0.31, x + 0.31], [y, y], **(look | {"marker": "none"}))
                page.plot(x, y, **(look | {"linestyle": "none"}))
                write(x + 0.45, y, names[model])
        save_figure(fig, output_path)
