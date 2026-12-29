"""
OUTPUT TOOLS: folders, figure style, saving of figures and printed results

Nothing here affects the numbers. The functions are shared by all scripts, so that
all figures look the same. The text in the figures is Lithuanian, as in the thesis.
"""

import contextlib
import io
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")                                           # draw to files, no window needed

# Folders of the repository
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "0. data"
RESULTS = ROOT / "2. results"
SIMULATION = ROOT / "3. simulation"
GRAPHS = ROOT / "graphs_lt"                              # the figures of the thesis

STORM_CSV = DATA / "events-US-1980-2024-Q4.csv"          # NOAA billion-dollar disasters
SP500_CSV = DATA / "sp500_daily_2000_2026Q3.csv"         # S&P 500 closing prices
SP500_CSV_2024 = DATA / "sp500_daily_2000_2024.csv"      # the same, only until end of 2024
RESIDUALS_CSV = RESULTS / "sp500" / "sp500_garch_residuals.csv"  # from financial_analysis.py

# Vilnius University colours
VU_BURGUNDY, VU_PINK = "#78003F", "#E64164"
VU_DARK_GREY, VU_LIGHT_GREY, VU_MID_GREY = "#414141", "#DCDCDC", "#8C8C8C"
# colour + marker of each measure (the markers also work in black-and-white print)
LOOK = {"VaR": dict(color=VU_MID_GREY, marker="D"),
        "ES": dict(color=VU_BURGUNDY, marker="o"),
        "Extremile": dict(color=VU_PINK, marker="s"),
        "Expectile": dict(color=VU_DARK_GREY, marker="v")}
# Lithuanian names of the measures in the figures
NAME_LT = {"VaR": "VaR", "ES": "ES", "Extremile": "Ekstremilis", "Expectile": "Ekspektilis"}


def apply_style(**changes):
    """Common matplotlib style; `changes` overrides single settings."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 10, "text.color": VU_DARK_GREY, "axes.labelcolor": VU_DARK_GREY,
        "xtick.color": VU_DARK_GREY, "ytick.color": VU_DARK_GREY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": VU_LIGHT_GREY,
        "legend.frameon": False, "savefig.bbox": "tight", **changes})


# Style of the figures that are drawn exactly as wide as the text of the thesis
# (16 cm), so that the letters are not made smaller on the page.
PAGE_WIDTH = 6.3                                         # inches = 16 cm
PAGE_STYLE = {
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "lines.linewidth": 1.6,
    "lines.markersize": 4.5, "axes.linewidth": 0.6, "axes.edgecolor": VU_DARK_GREY,
    "grid.linewidth": 0.5, "hatch.linewidth": 0.6, "savefig.bbox": None,
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold", "mathtext.cal": "sans", "mathtext.sf": "sans"}


def lt_number(value, digits=2):
    """Number with a decimal comma, as required in Lithuanian (0.25 -> 0,25)."""
    return f"{value:.{digits}f}".replace(".", ",")


def lt_short(value):
    """Shortest form of a number, with a decimal comma (0.975 -> 0,975)."""
    return f"{value:g}".replace(".", ",")


def figure_title(fig, text):
    """Bold title above the whole figure."""
    fig.suptitle(text, color=VU_BURGUNDY, fontweight="bold")


def save_figure(fig, name):
    """Save the figure as graphs_lt/name.png, the file used in the thesis."""
    GRAPHS.mkdir(exist_ok=True)
    fig.savefig(GRAPHS / f"{name}.png", dpi=300)
    print(f"saved graphs_lt/{name}.png")


def heading(text):
    """Print a section heading."""
    print(f"\n\n{text}\n")


class _Tee(io.TextIOBase):
    """Writes everything to several streams (here: the screen and a file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
        return len(text)

    def flush(self):
        for s in self.streams:
            s.flush()


@contextlib.contextmanager
def log_to(path):
    """Inside `with log_to(file):` everything printed is also saved to the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f, contextlib.redirect_stdout(_Tee(sys.stdout, f)):
        yield
