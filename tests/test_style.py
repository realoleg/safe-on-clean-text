import re

import matplotlib.pyplot as plt
import pytest

from safe_on_clean_text.paper import style


def test_a_missing_font_stops_the_build(monkeypatch):
    monkeypatch.setattr(style, "FONT", "No Such Times")
    with pytest.raises(RuntimeError, match="No Such Times"), style.figure_style():
        pass


def test_figures_embed_only_the_times_clone_as_truetype(tmp_path):
    with style.figure_style():
        fig, ax = plt.subplots(figsize=(style.COLUMN_WIDTH / style.CM_PER_INCH, 1))
        ax.set_title("text 0.90 \u2192 1,000")
        style.save_figure(fig, tmp_path / "figure")
    pdf = (tmp_path / "figure.pdf").read_bytes()
    fonts = set(re.findall(rb"/BaseFont /[A-Z]{6}\+(\w+)", pdf))
    assert fonts and all(name.startswith(b"STIX") for name in fonts)
    assert b"/Type3" not in pdf and b"/FontFile2" in pdf
