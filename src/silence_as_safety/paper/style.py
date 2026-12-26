from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.figure import Figure

# Draw to files only. Window backends depend on the screen: the one of macOS cuts a figure to whole pixels.
matplotlib.use("agg")

# Printed sizes of acl.sty in cm: A4 with 2.5 cm margins and 0.6 cm between the columns. Figures are drawn and saved at
# these sizes and never scaled, so the font sizes below are the printed ones.
CM_PER_INCH = 2.54
TEXT_WIDTH = 16.0
COLUMN_WIDTH = 7.7
TEXT_SIZE = 9
SMALL_SIZE = 8

# A free Times clone with the letter widths of the Times in the paper. It comes with matplotlib.
FONT = "STIXGeneral"

LILAC, CHAMPAGNE, FOAM, BLUE = "#8560AC", "#CFA354", "#69CBA3", "#145786"
INK, GREY = "#4A4A4A", "#7F7A7E"
ANSWER_COLORS = {"yes": "#CF7188", "cant_tell": "#D8C3EA", "no": BLUE}
ANSWER_LABELS = {"yes": "risk", "cant_tell": "can\u2019t tell", "no": "no risk"}
# The plate behind the name of a dataset. Nothing else has these colours.
PLATE = {"facecolor": "#DFEFF6", "edgecolor": "#3A9EC8", "linewidth": 0.7}

GRID = "#D3CFD2"
MAJOR_GRID = {"color": GRID, "linewidth": 0.6, "linestyle": (0, (4, 2.5))}
MINOR_GRID = {"color": GRID, "linewidth": 0.4, "linestyle": "-"}


def model_line(family: int, place: int) -> dict:
    """
    Settings of a line with markers. Models at the same place in their family share colour and marker shape. The first
    family has solid lines and full markers, the second dashed lines and open markers.
    """

    color, marker = [(LILAC, "o"), (CHAMPAGNE, "s"), (FOAM, "^"), (BLUE, "D")][place]
    look = {"color": color, "marker": marker, "linewidth": 1.2}
    if family == 0:
        return look | {"markersize": 4.3, "markeredgecolor": "w", "markeredgewidth": 0.5}
    return look | {"linestyle": (0, (4, 1.8)), "markersize": 3.5, "markerfacecolor": "w", "markeredgewidth": 1.0}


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
            "figure.dpi": 300,  # text is measured at the resolution it is saved in
            "savefig.dpi": 300,
            "pdf.fonttype": 42,  # TrueType, embedded
            "font.family": FONT,
            "font.size": TEXT_SIZE,
            "text.color": INK,
            "axes.edgecolor": GRID,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
        }
        | {
            f"{axis}tick.{setting}": value
            for axis in "xy"
            for setting, value in {
                "labelsize": SMALL_SIZE,
                "labelcolor": INK,
                "major.size": 0,
                "minor.size": 0,
                "major.pad": 5,
            }.items()
        }
    ):
        yield


def save_figure(fig: Figure, output_path: Path) -> None:
    """
    PDF and PNG of exactly the figure size (no tight bounding box). The PDF has no creation date, so rebuilding gives
    identical files.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(output_path.with_suffix(".png"))
    plt.close(fig)
