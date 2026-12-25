from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

BACKGROUND = "#ffffff"
EC_DAY = ["#02692b", "#dd8e00", "#723f93", "#db5683", "#4e88cb"]
LIGHT_GREY = "#D9D9D9"
INK = "#4A4A4A"
GREY = "#8A8A8A"
GRID = LIGHT_GREY
# The three answers have the same colours in every figure.
ANSWER_COLORS = {"yes": EC_DAY[0], "cant_tell": LIGHT_GREY, "no": EC_DAY[1]}
ANSWER_LABELS = {"yes": "risk", "cant_tell": "can't tell", "no": "no risk"}
# An arrow or line that carries the message, and one beside it.
STRONG, LIGHT = EC_DAY[1], "#B4B4B4"
# Figures are drawn at their printed size and saved at exactly that size, so the font sizes below are the printed sizes.
# Text width of acl.sty: A4 with 2.5 cm margins. Text is Computer Modern (cmr10 + mathtext "cm");
# cmr10 has the TeX OT1 layout, so plain strings must avoid < > { } _ | \ " and non-ASCII characters: use mathtext.
CM_PER_INCH = 2.54
TEXT_WIDTH = 16.0 / CM_PER_INCH
COLUMN_WIDTH = 7.7 / CM_PER_INCH
TEXT_SIZE = 9
SMALL_SIZE = 8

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


def model_line(model: str) -> dict:
    """
    Settings of a line with markers for one model.
    """

    color, line, marker = MODEL_STYLES[model]
    face = color if line == "-" else BACKGROUND
    return {"color": color, "linestyle": line, "marker": marker, "markersize": 3.5, "markerfacecolor": face}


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
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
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


def format_axes(ax: Axes) -> None:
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
