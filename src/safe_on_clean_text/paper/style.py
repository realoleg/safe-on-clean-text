from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# Printed sizes of acl.sty: A4 with 2.5 cm margins and 0.6 cm between the columns. Figures are drawn and saved at these
# sizes and never scaled, so the font sizes below are the printed ones.
CM_PER_INCH = 2.54
TEXT_WIDTH = 16.0 / CM_PER_INCH
COLUMN_WIDTH = 7.7 / CM_PER_INCH
TEXT_SIZE = 9
SMALL_SIZE = 8

# A free Times clone with the letter widths of the Times in the paper. It comes with matplotlib.
FONT = "STIXGeneral"

INK = "#4A4A4A"
GREY = "#7F7A7E"
GRID = "#E9E6E8"
# The three answers have the same colours in every figure, and nothing else has them.
ANSWER_COLORS = {"yes": "#CF7188", "cant_tell": "#D8C3EA", "no": "#145786"}
ANSWER_LABELS = {"yes": "risk", "cant_tell": "can\u2019t tell", "no": "no risk"}
# An arrow or line that carries the message, and one beside it.
STRONG, LIGHT = "#8560AC", "#B4AEB3"

# Colour of the family, line style and marker of every model. Colour never tells two models apart.
LLM, TRAINED = "#8560AC", "#3A9EC8"
MODEL_STYLES = {
    "qwen": (LLM, "-", "o"),
    "gemma": (LLM, "--", "s"),
    "gpt": (LLM, "-.", "^"),
    "deepseek": (LLM, ":", "D"),
    "tfidf_logreg": (TRAINED, "-", "o"),
    "distilbert": (TRAINED, "--", "s"),
    "roberta": (TRAINED, "-.", "^"),
    "mentalroberta": (TRAINED, ":", "D"),
}


def model_line(model: str) -> dict:
    """
    Settings of a line with markers for one model.
    """

    color, line, marker = MODEL_STYLES[model]
    return {"color": color, "linestyle": line, "marker": marker, "markersize": 4, "markerfacecolor": "w"}


def require_font() -> None:
    """
    Stop if the font is not there: matplotlib would only warn and draw with another one.
    """

    try:
        font_manager.findfont(FONT, fallback_to_default=False)
    except ValueError as error:
        raise RuntimeError(f"font {FONT} not found; it is part of matplotlib, run `uv sync --reinstall`") from error


@contextmanager
def figure_style() -> Iterator[None]:
    require_font()
    with plt.rc_context(
        {
            "savefig.dpi": 300,
            "pdf.fonttype": 42,  # TrueType, embedded
            "font.family": FONT,
            "mathtext.fontset": "stix",
            "axes.unicode_minus": True,
            "font.size": TEXT_SIZE,
            "axes.titlesize": TEXT_SIZE,
            "axes.labelsize": TEXT_SIZE,
            "xtick.labelsize": SMALL_SIZE,
            "ytick.labelsize": SMALL_SIZE,
            "legend.fontsize": SMALL_SIZE,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.labelcolor": INK,
            "ytick.labelcolor": INK,
            "xtick.color": GRID,
            "ytick.color": GRID,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
        }
    ):
        yield


def format_axes(ax: Axes) -> None:
    ax.grid(axis="y")
    ax.tick_params(length=0)


def save_figure(fig: Figure, output_path: Path) -> None:
    """
    PDF and PNG of exactly the figure size (no tight bounding box). The PDF has no creation date, so rebuilding gives
    identical files.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(output_path.with_suffix(".png"))
    plt.close(fig)
