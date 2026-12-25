from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from safe_on_clean_text.paper.style import INK, TEXT_WIDTH, figure_style, format_axes, model_line, save_figure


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
