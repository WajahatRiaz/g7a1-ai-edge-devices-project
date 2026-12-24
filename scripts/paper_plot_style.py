"""Shared print style for paper plots.

IEEE graphics: Times-compatible type, one size across figures, and
9 pt at the final printed width. Full-width figures are 7.16 in;
column figures are 3.50 in.
"""

from __future__ import annotations

from pathlib import Path

INK = "#141414"
SECONDARY = "#5C5C5C"
TERTIARY = "#8A8A8A"
STROKE = "#E4E4E7"
FILL = "#F4F4F5"
ACCENT = "#3B6FD8"
ACCENT_SOFT = "#D6E2F8"
KEEP = "#1F7A4D"
DROP = "#B42318"
NEUTRAL = "#A1A1AA"
WHITE = "#FFFFFF"

COL_W = 3.50
FULL_W = 7.16
FONT_PT = 9
DPI = 300

TERMESS = Path(
    "/home/wajahat/.TinyTeX/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-regular.otf"
)
TERMESS_BOLD = Path(
    "/home/wajahat/.TinyTeX/texmf-dist/fonts/opentype/public/tex-gyre/texgyretermes-bold.otf"
)

SHORT = {
    "Q8 + prompt cache": "Q8 + cache",
    "Fine-tuned Q4 + filter + checker (22 Dec)": "FT Q4 + checker",
    "Fine-tuned Q4 + checker (22 Dec)": "FT Q4 + checker",
    "Q4 imatrix + cache + filter": "Q4 + filter",
    "Q4 imatrix + cache + filter + checker": "Q4 + checker",
}


def short_label(label: str) -> str:
    return SHORT.get(label, label)


def apply_rc() -> None:
    import matplotlib as mpl
    from matplotlib import font_manager

    if TERMESS.is_file():
        font_manager.fontManager.addfont(str(TERMESS))
    if TERMESS_BOLD.is_file():
        font_manager.fontManager.addfont(str(TERMESS_BOLD))

    mpl.rcParams.update(
        {
            "font.family": "TeX Gyre Termes",
            "font.size": FONT_PT,
            "axes.titlesize": FONT_PT,
            "axes.labelsize": FONT_PT,
            "axes.titleweight": "regular",
            "axes.labelcolor": INK,
            "axes.edgecolor": STROKE,
            "axes.linewidth": 0.8,
            "axes.facecolor": WHITE,
            "figure.facecolor": WHITE,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": FONT_PT,
            "ytick.labelsize": FONT_PT,
            "text.color": INK,
            "grid.color": STROKE,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": FONT_PT,
            "savefig.dpi": DPI,
            "savefig.bbox": None,
            "savefig.facecolor": WHITE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(ax, *, grid: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(STROKE)
    ax.spines["bottom"].set_color(STROKE)
    ax.tick_params(length=0, pad=3, labelsize=FONT_PT)
    if grid:
        ax.grid(axis=grid, zorder=0)
        ax.set_axisbelow(True)


def save_fig(fig, path) -> None:
    fig.savefig(path, dpi=DPI)
