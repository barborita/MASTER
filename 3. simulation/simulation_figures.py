"""
FIGURES OF THE SIMULATION STUDY (thesis, Section 6.2)

Draws two figures from the files saved by simulation.py; nothing is simulated here.
  graphs_lt/sim_winner_map_lt.png           Figure 5   most precise measure, Pareto losses
  graphs_lt/sim_winner_map_student_lt.png   Figure 6   the same, Student-t losses

Hatched cells mean that fewer than 10 observations are expected above the capital (the
reliability rule of Section 3.6), so the estimate rests on very few losses.
Run time: a few seconds.
"""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")                                # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1. thesis scripts"))    # the shared modules are there
from output_tools import (LOOK, NAME_LT, PAGE_STYLE, PAGE_WIDTH, VU_BURGUNDY,  # noqa: E402
                          VU_DARK_GREY, VU_MID_GREY, apply_style, lt_number, lt_short,
                          save_figure)
from risk_measures import MIN_TAIL_OBS  # noqa: E402

TIE = 0.05               # two measures whose widths differ by less than 5% count as equal
SHORT = {"VaR": "VaR", "ES": "ES", "Extremile": "Ekstr.", "Expectile": "Eksp."}


def es_label(level):
    """Capital level as ES with a subscript, for example ES_{0,975}."""
    text = f"{level:.3f}".removesuffix("0").replace(".", "{,}")
    return "$\\mathrm{ES}_{" + text + "}$"


def winner_cell(ax, x, y, cell):
    """One cell: name of the most precise measure and the two smallest widths. Grey
    with '≈': the two best measures differ by less than 5%. Hatched: fewer than 10
    observations are expected above the capital."""
    cell = cell.sort_values("true_rel_width")
    best, second = cell.iloc[0], cell.iloc[1]
    tie = second.true_rel_width / best.true_rel_width - 1 < TIE
    few = best.obs_above < MIN_TAIL_OBS
    face = "#EDEDED" if tie else LOOK[best.measure]["color"]
    name = SHORT[best.measure] + (f" ≈ {SHORT[second.measure]}" if tie else "")
    widths = " / ".join(lt_number(100 * s.true_rel_width, 1) + "%" for s in (best, second))
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=face, edgecolor="white", lw=1.5,
                           hatch="////" if few else None, zorder=1))
    text = dict(ha="center", va="center", color=VU_DARK_GREY if tie else "white", zorder=2,
                bbox=dict(boxstyle="round,pad=0.25", fc=face, ec="none") if few else None)
    ax.text(x, y - 0.13, name, fontweight="bold", fontsize=8, **text)
    ax.text(x, y + 0.22, widths, fontsize=6.5, **text)


def figure_winner_map(res, tail_column, symbol, name):
    """One panel per sample size; rows = tail index, columns = capital level."""
    ns, levels = sorted(res.n.unique()), sorted(res.level.unique())
    tails = sorted(res[tail_column].unique(), reverse=True)          # lightest tail on top
    with mpl.rc_context(PAGE_STYLE):
        height = len(ns) * (0.36 * len(tails) + 0.55) + 0.55
        fig, axes = plt.subplots(len(ns), 1, layout="constrained", figsize=(PAGE_WIDTH, height))
        for ax, n in zip(axes, ns):
            for y, tail in enumerate(tails):
                for x, level in enumerate(levels):
                    cell = res[(res.n == n) & (res[tail_column] == tail) & (res.level == level)]
                    winner_cell(ax, x, y, cell)
            ax.set_xlim(-0.5, len(levels) - 0.5)
            ax.set_ylim(len(tails) - 0.5, -0.5)
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels([es_label(v) for v in levels])
            ax.set_yticks(range(len(tails)))
            ax.set_yticklabels([f"{symbol} = {lt_short(v)}" for v in tails])
            ax.tick_params(length=0)
            ax.grid(False)
            ax.spines[["left", "bottom"]].set_visible(False)
            ax.set_title(f"$n$ = {n}", loc="left", fontweight="bold",
                         color=VU_BURGUNDY, pad=4)
        axes[-1].set_xlabel("Kapitalas $C$ (tikrasis ES šiame lygmenyje)")
        # the expectile is not in the legend, because it is never the most precise
        shown = ["VaR", "ES", "Extremile"]
        handles = [Patch(facecolor=LOOK[m]["color"], edgecolor="none") for m in shown]
        handles += [Patch(facecolor="#EDEDED", edgecolor="none"),
                    Patch(facecolor="white", edgecolor=VU_MID_GREY, hatch="////", lw=0.6)]
        fig.legend(handles, [NAME_LT[m] for m in shown]
                   + [f"skirtumas < {TIE:.0%} (≈)",
                      f"< {MIN_TAIL_OBS} tikėtinų stebėjimų virš $C$"],
                   loc="outside lower center", ncol=5, handlelength=1.6, columnspacing=1.0,
                   fontsize=7.5)
        save_figure(fig, name)
        plt.close(fig)


def main():
    """Loads the saved results and draws both figures."""
    apply_style(**{"axes.titlesize": 11, "axes.edgecolor": VU_DARK_GREY})
    pareto = pd.read_csv(HERE / "sim_grid.csv")
    student = pd.read_csv(HERE / "sim_student.csv")
    figure_winner_map(pareto, "alpha", "$a$", "sim_winner_map_lt")
    figure_winner_map(student, "nu", "$\\nu$", "sim_winner_map_student_lt")


if __name__ == "__main__":
    main()
