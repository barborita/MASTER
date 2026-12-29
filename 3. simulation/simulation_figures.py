"""
FIGURES OF THE SIMULATION STUDY
===============================
Draws all simulation figures from the files saved by simulation.py. Nothing is
simulated here, so the script takes about a minute.

Figures used in the thesis (Lithuanian versions in the folder graphs_lt)
  sim_winner_map            Figure 5   most precise measure, Pareto losses
  sim_winner_map_student    Figure 6   most precise measure, Student-t losses

Additional figures (not in the thesis; they show the same results in other ways)
  sim_var_coverage          coverage of the VaR interval against n (numbers of
                            Tables 6 and 7) with the limits of Theorem 4.1
  sim_price_n200/1000/5000  true width of every measure, Pareto losses
  sim_student_price         the same for Student-t losses
  sim_student_ratio         ratios of the widths, Student-t losses
  sim_coverage              coverage of the asymptotic intervals of all measures
  sim_boxplots              all estimates divided by the true capital
  sim_densities             distribution of the standardised errors against N(0, 1)

English versions are saved next to this script. In all figures hollow markers or
hatched cells mean that fewer than 10 observations are expected above the capital
(the reliability rule of Section 3.6), so the estimate rests on very few losses.
"""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")                                # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy.stats import gaussian_kde, norm  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1. thesis scripts"))    # the shared modules are there
from output_tools import (GRAPHS_LT, LOOK, PAGE_STYLE, PAGE_WIDTH, VU_BURGUNDY,  # noqa: E402
                          VU_DARK_GREY, VU_LIGHT_GREY, VU_MID_GREY, VU_PINK, apply_style,
                          figure_title, lt_number, save_figure)
from risk_measures import MEASURES, MIN_TAIL_OBS, Z95  # noqa: E402
from simulation import pareto_limit_ratios  # noqa: E402
from var_coverage_limit import pareto_limit  # noqa: E402

TIE = 0.05               # two measures whose widths differ by less than 5% count as equal
FIGURE_LEVEL = 0.90      # capital = true ES-90 in the coverage, boxplot and density figures


# ===========================================================================
# HELPERS
# ===========================================================================
def number(value, digits, lang):
    """Number with a decimal point (en) or a decimal comma (lt)."""
    return lt_number(value, digits) if lang == "lt" else f"{value:.{digits}f}"


def short_number(value, lang):
    """2.5 -> '2.5' or '2,5'; 4.0 -> '4'."""
    return number(value, 1, lang).removesuffix("0").rstrip(",.")


def es_label(level, lang):
    """Capital level as ES with a subscript, for example ES_{0.975}."""
    text = f"{level:.3f}".removesuffix("0")
    return "$\\mathrm{ES}_{" + (text.replace(".", "{,}") if lang == "lt" else text) + "}$"


def sample_size_label(n, lang):
    """20000 -> '20,000' (en) or '20 000' (lt); smaller numbers stay as they are."""
    return f"{int(n):,}".replace(",", " " if lang == "lt" else ",") if n >= 10_000 else str(int(n))


def save_page_figure(fig, name, lang):
    """Saves a figure that is drawn separately in English and in Lithuanian."""
    if lang == "lt":
        GRAPHS_LT.mkdir(exist_ok=True)
        save_figure(fig, GRAPHS_LT, name + "_lt", lithuanian=False)
    else:
        save_figure(fig, HERE, name, lithuanian=False)
    plt.close(fig)


def plot_reliable(ax, x, y, few, look):
    """Solid line and filled markers where the estimate is reliable; dotted line and
    hollow markers where fewer than 10 observations are expected above the capital."""
    x, y, few = np.asarray(x), np.asarray(y), np.asarray(few)
    colour, marker = look["color"], look["marker"]
    ax.plot(x, y, color=colour, lw=1.3, ls=":", zorder=1)
    ax.plot(x, np.where(few, np.nan, y), color=colour, lw=2.4, zorder=2)
    ax.plot(x[~few], y[~few], ls="none", marker=marker, color=colour, zorder=3)
    ax.plot(x[few], y[few], ls="none", marker=marker, mfc="white", mec=colour, mew=1.5, zorder=3)


def few_above(df):
    """True where fewer than 10 observations are expected above the capital."""
    return (df.obs_above < MIN_TAIL_OBS).to_numpy()


def measure_handles():
    """Legend entries of the four measures."""
    return [Line2D([], [], color=LOOK[m]["color"], marker=LOOK[m]["marker"], lw=2.4)
            for m in MEASURES]


def few_handle():
    """Legend entry for settings with fewer than 10 expected observations above the capital."""
    return Line2D([], [], color=VU_DARK_GREY, ls=":", marker="o", mfc="white", mec=VU_DARK_GREY)


def capital_axis(ax, levels, **kw):
    """Horizontal axis with the capital levels ES-80, ..., ES-99."""
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"ES-{v * 100:g}" for v in levels], **kw)


def percent_axis(ax):
    """Vertical axis in percent."""
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")


# ===========================================================================
# FIGURES 5 AND 6 OF THE THESIS: WHICH MEASURE IS THE MOST PRECISE?
# ===========================================================================
WINNER_TEXT = {
    "en": dict(short={"VaR": "VaR", "ES": "ES", "Extremile": "Extr.", "Expectile": "Expt."},
               long={"VaR": "VaR", "ES": "ES", "Extremile": "Extremile"},
               xlabel="Capital $C$ (true ES at this level)",
               tie=f"difference < {TIE:.0%} (≈)",
               few=f"< {MIN_TAIL_OBS} observations expected above $C$"),
    "lt": dict(short={"VaR": "VaR", "ES": "ES", "Extremile": "Ekstr.", "Expectile": "Eksp."},
               long={"VaR": "VaR", "ES": "ES", "Extremile": "Ekstremilis"},
               xlabel="Kapitalas $C$ (tikrasis ES šiame lygmenyje)",
               tie=f"skirtumas < {TIE:.0%} (≈)",
               few=f"< {MIN_TAIL_OBS} tikėtinų stebėjimų virš $C$")}


def winner_cell(ax, x, y, cell, lang):
    """One cell: name of the most precise measure and the two smallest widths. Grey
    with '≈': the two best measures differ by less than 5%. Hatched: fewer than 10
    observations are expected above the capital."""
    short = WINNER_TEXT[lang]["short"]
    cell = cell.sort_values("true_rel_width")
    best, second = cell.iloc[0], cell.iloc[1]
    tie = second.true_rel_width / best.true_rel_width - 1 < TIE
    few = best.obs_above < MIN_TAIL_OBS
    face = "#EDEDED" if tie else LOOK[best.measure]["color"]
    name = short[best.measure] + (f" ≈ {short[second.measure]}" if tie else "")
    widths = " / ".join(number(100 * s.true_rel_width, 1, lang) + "%" for s in (best, second))
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, facecolor=face, edgecolor="white", lw=1.5,
                           hatch="////" if few else None, zorder=1))
    text = dict(ha="center", va="center", color=VU_DARK_GREY if tie else "white", zorder=2,
                bbox=dict(boxstyle="round,pad=0.25", fc=face, ec="none") if few else None)
    ax.text(x, y - 0.13, name, fontweight="bold", fontsize=8, **text)
    ax.text(x, y + 0.22, widths, fontsize=6.5, **text)


def figure_winner_map(res, tail_column, symbol, name, lang):
    """One panel per sample size; rows = tail index, columns = capital level."""
    text = WINNER_TEXT[lang]
    ns, levels = sorted(res.n.unique()), sorted(res.level.unique())
    tails = sorted(res[tail_column].unique(), reverse=True)          # lightest tail on top
    with mpl.rc_context(PAGE_STYLE):
        height = len(ns) * (0.36 * len(tails) + 0.55) + 0.55
        fig, axes = plt.subplots(len(ns), 1, layout="constrained", figsize=(PAGE_WIDTH, height))
        for ax, n in zip(axes, ns):
            for y, tail in enumerate(tails):
                for x, level in enumerate(levels):
                    cell = res[(res.n == n) & (res[tail_column] == tail) & (res.level == level)]
                    winner_cell(ax, x, y, cell, lang)
            ax.set_xlim(-0.5, len(levels) - 0.5)
            ax.set_ylim(len(tails) - 0.5, -0.5)
            ax.set_xticks(range(len(levels)))
            ax.set_xticklabels([es_label(v, lang) for v in levels])
            ax.set_yticks(range(len(tails)))
            ax.set_yticklabels([f"{symbol} = {short_number(v, lang)}" for v in tails])
            ax.tick_params(length=0)
            ax.grid(False)
            ax.spines[["left", "bottom"]].set_visible(False)
            ax.set_title(f"$n$ = {sample_size_label(n, lang)}", loc="left", fontweight="bold",
                         color=VU_BURGUNDY, pad=4)
        axes[-1].set_xlabel(text["xlabel"])
        # the expectile is not in the legend, because it is never the most precise
        handles = [Patch(facecolor=LOOK[m]["color"], edgecolor="none") for m in text["long"]]
        handles += [Patch(facecolor="#EDEDED", edgecolor="none"),
                    Patch(facecolor="white", edgecolor=VU_MID_GREY, hatch="////", lw=0.6)]
        fig.legend(handles, [*text["long"].values(), text["tie"], text["few"]],
                   loc="outside lower center", ncol=5, handlelength=1.6, columnspacing=1.0,
                   fontsize=7.5)
        save_page_figure(fig, name, lang)


# ===========================================================================
# ADDITIONAL FIGURE: COVERAGE OF THE VaR INTERVAL AND THE LIMIT OF THEOREM 4.1
# ===========================================================================
COVERAGE_TEXT = {
    "en": dict(paper="Paper's density rule", hs="Hall–Sheather estimate",
               ylabel="Coverage of the VaR 95% interval", xlabel="Sample size $n$",
               nominal="nominal level 95%", limit="limit of Theorem 4.1"),
    "lt": dict(paper="Straipsnio tankio taisyklė", hs="Hall–Sheather įvertis",
               ylabel="VaR 95% PI padengimas", xlabel="Imties dydis $n$",
               nominal="nominalus lygmuo 95%", limit="4.1 teoremos riba")}


def figure_var_coverage(res, lang):
    """Left: density rule of the paper with the limits of Theorem 4.1 (dotted).
    Right: Hall-Sheather estimate. One row per capital, one line per tail index."""
    text = COVERAGE_TEXT[lang]
    tails = sorted(res.alpha.unique(), reverse=True)
    colours = dict(zip(tails, ["#E8A9C4", "#D06A96", "#A8326A", "#78003F", "#3E0021"]))
    markers = dict(zip(tails, "osD^v"))
    levels, ns = sorted(res.level.unique()), sorted(res.n.unique())
    dotted = (0, (1, 1.5))
    with mpl.rc_context(PAGE_STYLE):
        fig, axes = plt.subplots(len(levels), 2, figsize=(PAGE_WIDTH, 0.4 + 2.25 * len(levels)),
                                 sharex=True, sharey=True, squeeze=False, layout="constrained")
        for row, level in zip(axes, levels):
            for ax, method, title in zip(row, ("paper rule", "Hall-Sheather"),
                                         (text["paper"], text["hs"])):
                for a in tails:
                    s = res[(res.alpha == a) & (res.level == level)
                            & (res.density == method)].sort_values("n")
                    ax.plot(s.n, s.coverage, color=colours[a], marker=markers[a], zorder=3)
                    if method == "paper rule":
                        limit = pareto_limit(a, level)["limit"]
                        ax.hlines(limit, ns[0], ns[-1], color=colours[a], lw=1, ls=dotted, zorder=2)
                ax.axhline(0.95, color=VU_DARK_GREY, lw=0.8, ls="--", zorder=1)
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(mpl.ticker.FixedLocator(ns))
                ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
                ax.set_xticklabels([sample_size_label(v, lang) for v in ns])
                ax.set_xlim(ns[0] / 1.4, ns[-1] * 1.4)
                ax.set_ylim(0, 1.05)
                percent_axis(ax)
                ax.set_title(f"{title}, $C$ = {es_label(level, lang)}", loc="left",
                             fontweight="bold", color=VU_BURGUNDY, pad=4)
            row[0].text(ns[0], 0.965, text["nominal"], fontsize=7.5, va="bottom")
            row[0].set_ylabel(text["ylabel"])
        for ax in axes[-1]:
            ax.set_xlabel(text["xlabel"])
        handles = [Line2D([], [], color=colours[a], marker=markers[a], lw=1.6) for a in tails]
        handles.append(Line2D([], [], color=VU_DARK_GREY, lw=1, ls=dotted))
        fig.legend(handles, [f"$a$ = {short_number(a, lang)}" for a in tails] + [text["limit"]],
                   loc="outside lower center", ncol=6, handlelength=2.2, columnspacing=1.2)
        save_page_figure(fig, "sim_var_coverage", lang)


# ===========================================================================
# ADDITIONAL FIGURES: TRUE WIDTHS
# ===========================================================================
PRICE_NOTE = """How to read this figure

Losses are simulated from a Pareto distribution
with tail index a (smaller a = heavier tail).

At each capital level, all four measures are set
to the level that gives exactly the TRUE capital.

Vertical axis: spread of the R = 2000 estimates
around the truth (2.5%-97.5%), relative to the
capital. Lower = the measure pins down the capital
more precisely. No formula is involved.

Hollow markers: the sample barely reaches this
capital, so every estimate is mostly extrapolation."""


def figure_price(grid, n):
    """Pareto losses: true relative width against the capital, one panel per tail index."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True)
    *panels, legend_ax = axes.ravel()
    levels = sorted(grid.level.unique())
    for ax, a in zip(panels, sorted(grid.alpha.unique(), reverse=True)):
        for m in MEASURES:
            s = grid[(grid.n == n) & (grid.alpha == a) & (grid.measure == m)].sort_values("level")
            plot_reliable(ax, range(len(s)), s.true_rel_width, few_above(s), LOOK[m])
        ax.set_title(f"Tail index a = {a:g}" + ("  (variance infinite)" if a <= 2 else ""),
                     loc="left", fontweight="bold")
        capital_axis(ax, levels)
        percent_axis(ax)
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.set_xlabel("Capital level (true ES at this level)")
        ax.set_ylabel("True relative width (95%)")
    legend_ax.axis("off")
    legend_ax.legend(measure_handles() + [few_handle()],
                     MEASURES + [f"< {MIN_TAIL_OBS} observations expected above the capital"],
                     loc="upper left", fontsize=9.5)
    legend_ax.text(0.02, 0.58, PRICE_NOTE, transform=legend_ax.transAxes, va="top", fontsize=9.5,
                   linespacing=1.35)
    figure_title(fig, f"True statistical price at matched capital, n = {n}")
    fig.tight_layout()
    save_figure(fig, HERE, f"sim_price_n{n}")
    plt.close(fig)


def figure_student_price(res):
    """Student-t losses: one row per sample size, one column per tail index. Markers =
    simulation, thin dashed lines = asymptotic formula at the true distribution."""
    ns, nus = sorted(res.n.unique()), sorted(res.nu.unique(), reverse=True)
    fig, axes = plt.subplots(len(ns), len(nus), figsize=(4.2 * len(nus), 3.4 * len(ns) + 0.8),
                             sharey="row", squeeze=False)
    for row, n in zip(axes, ns):
        for ax, nu in zip(row, nus):
            for m in MEASURES:
                s = res[(res.n == n) & (res.nu == nu) & (res.measure == m)].sort_values("level")
                ax.plot(range(len(s)), s.theory_rel_width, color=LOOK[m]["color"], lw=1, ls="--",
                        zorder=1)
                plot_reliable(ax, range(len(s)), s.true_rel_width, few_above(s), LOOK[m])
            ax.set_title(f"$\\nu$ = {nu:g}, n = {n}", loc="left", fontweight="bold")
            capital_axis(ax, sorted(res.level.unique()), fontsize=8.5)
            percent_axis(ax)
            ax.tick_params(labelleft=True)
        row[0].set_ylabel("True relative width (95%)")
    for ax in axes[-1]:
        ax.set_xlabel("Capital level (true ES at this level)")
    formula = Line2D([], [], color=VU_DARK_GREY, lw=1, ls="--")
    fig.legend(measure_handles() + [formula, few_handle()],
               MEASURES + ["asymptotic formula at the true distribution",
                           f"< {MIN_TAIL_OBS} observations expected above the capital"],
               loc="lower center", ncol=3, fontsize=9.5, bbox_to_anchor=(0.5, -0.06))
    figure_title(fig, "Student-t: true statistical price at matched capital")
    fig.tight_layout()
    save_figure(fig, HERE, "sim_student_price")
    plt.close(fig)


def figure_student_ratio(res):
    """Ratios ES / VaR and expectile / ES of the widths, Student-t, largest sample.
    Markers = simulation, dotted = asymptotic formula, dashed = limit far in the tail
    for a Pareto tail with a = nu."""
    n = int(res.n.max())
    looks = {3.0: (VU_PINK, "s"), 4.0: (VU_BURGUNDY, "o"), 6.0: (VU_DARK_GREY, "D")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    panels = (("ES", "VaR", "ES width / VaR width",
               "above 1: VaR more precise\nbelow 1: ES more precise"),
              ("Expectile", "ES", "Expectile width / ES width",
               "above 1: expectile less precise than ES"))
    for k, (ax, (top, bottom, title, note)) in enumerate(zip(axes, panels)):
        for nu, (colour, marker) in looks.items():
            s = res[(res.n == n) & (res.nu == nu)].pivot(
                index="level", columns="measure", values=["true_rel_width", "theory_rel_width"])
            x = range(len(s))
            simulated, formula = s["true_rel_width"], s["theory_rel_width"]
            ax.plot(x, simulated[top] / simulated[bottom], color=colour, marker=marker,
                    label=f"$\\nu$ = {nu:g}")
            ax.plot(x, formula[top] / formula[bottom], color=colour, lw=1.2, ls=":")
            ax.axhline(pareto_limit_ratios(nu)[k], color=colour, lw=1, ls="--")
        ax.axhline(1, color=VU_LIGHT_GREY, lw=2.5, zorder=0)
        capital_axis(ax, s.index)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_title(note, loc="right", fontsize=8.5, color=VU_DARK_GREY)
        ax.set_xlabel("Capital level (true ES at this level)")
        ax.set_ylabel("Ratio of true relative widths")
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Line2D([], [], color=VU_DARK_GREY, lw=1.2, ls=":"),
                Line2D([], [], color=VU_DARK_GREY, lw=1, ls="--")]
    labels += ["dotted: asymptotic formula at the true distribution",
               "dashed: Pareto theorem with a = nu (deep-tail limit)"]
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9,
               bbox_to_anchor=(0.5, -0.08))
    figure_title(fig, f"Does the Pareto theorem hold for Student-t? (n = {n}, "
                      "markers = simulation)")
    fig.tight_layout()
    save_figure(fig, HERE, "sim_student_ratio")
    plt.close(fig)


# ===========================================================================
# ADDITIONAL FIGURES: ARE THE ASYMPTOTIC INTERVALS CORRECT?
# ===========================================================================
def figure_coverage(grid, var_methods):
    """Coverage of the asymptotic 95% interval against the tail index, Pareto losses.
    For VaR both density estimates are shown."""
    ns = sorted(grid.n.unique())
    paper_look = dict(color=VU_LIGHT_GREY, marker="D")
    fig, axes = plt.subplots(1, len(ns), figsize=(4.4 * len(ns), 4.6), sharey=True)
    for ax, n in zip(axes, ns):
        s = grid[(grid.n == n) & (grid.level == FIGURE_LEVEL)].sort_values("alpha")
        v = var_methods[(var_methods.n == n) & (var_methods.level == FIGURE_LEVEL)]
        few = few_above(s[s.measure == "VaR"])
        for method, look in (("Hall-Sheather", LOOK["VaR"]), ("paper rule", paper_look)):
            vm = v[v.density == method].sort_values("alpha")
            plot_reliable(ax, vm.alpha, vm.coverage, few, look)
        for m in MEASURES[1:]:
            sm = s[s.measure == m]
            plot_reliable(ax, sm.alpha, sm.formula_coverage, few, LOOK[m])
        ax.axhline(0.95, color=VU_DARK_GREY, lw=1, ls="--")
        ax.text(s.alpha.max(), 0.96, "nominal 95%", fontsize=8.5, ha="left", va="bottom")
        ax.invert_xaxis()                                   # heavier tail to the right
        ax.set_ylim(0, 1.02)
        ax.set_title(f"n = {n}", loc="left", fontweight="bold")
        ax.set_xlabel("Tail index a  (heavier tail →)")
        percent_axis(ax)
        ax.tick_params(labelleft=True)
    axes[0].set_ylabel("Coverage of the paper's 95% interval\n"
                       f"(capital = true ES-{FIGURE_LEVEL * 100:g})")
    handles = measure_handles() + [Line2D([], [], lw=2.4, **paper_look), few_handle()]
    labels = ["VaR (Hall–Sheather)", *MEASURES[1:], "VaR (paper's density rule)",
              f"< {MIN_TAIL_OBS} obs. expected above capital"]
    fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.06))
    figure_title(fig, "Do the framework's asymptotic intervals hold? (share containing the truth)")
    fig.tight_layout()
    save_figure(fig, HERE, "sim_coverage")
    plt.close(fig)


def figure_boxplots(raw):
    """All estimates divided by the true capital: one row per tail index, one column
    per sample size. Box = middle 50%, whiskers = middle 95% of the estimates."""
    raw = raw[raw.level == FIGURE_LEVEL]
    tails, ns = sorted(raw.alpha.unique(), reverse=True), sorted(raw.n.unique())
    fig, axes = plt.subplots(len(tails), len(ns), figsize=(3.6 * len(ns), 3.6 * len(tails)),
                             sharey="row", squeeze=False)
    for row, a in zip(axes, tails):
        for ax, n in zip(row, ns):
            s = raw[(raw.alpha == a) & (raw.n == n)]
            for k, m in enumerate(MEASURES, 1):
                line = dict(color=LOOK[m]["color"], lw=1.5)
                ax.boxplot(s[s.measure == m].ratio, positions=[k], widths=0.6, whis=(2.5, 97.5),
                           showfliers=False, patch_artist=True, whiskerprops=line, capprops=line,
                           medianprops=dict(color="white", lw=2),
                           boxprops=dict(facecolor=LOOK[m]["color"], edgecolor=LOOK[m]["color"]))
            ax.axhline(1, color=VU_DARK_GREY, lw=1, ls="--")
            ax.set_xticks(range(1, 5))
            ax.set_xticklabels(MEASURES, fontsize=9)
            ax.tick_params(labelleft=True)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"a = {a:g}, n = {n}", loc="left", fontweight="bold", fontsize=10)
        row[0].set_ylabel("Estimate / true capital")
    fig.text(0.5, -0.03, "Each box: 2000 estimates of the same true capital (true "
             f"ES-{FIGURE_LEVEL * 100:g}), divided by the truth; dashed line = perfect estimate.\n"
             "Box = middle 50% of estimates, whiskers = middle 95%. Shorter whiskers = more "
             "precise. All four measures target the same capital.", ha="center", fontsize=9,
             linespacing=1.4)
    figure_title(fig, "How far off are the estimates? (paper-style boxplots)")
    fig.tight_layout()
    save_figure(fig, HERE, "sim_boxplots")
    plt.close(fig)


def figure_densities(raw):
    """Distribution of (estimate - truth) / true asymptotic standard error against the
    N(0, 1) density, as in Figures 2 and 5 of Debrauwer et al."""
    raw = raw[raw.level == FIGURE_LEVEL]
    tails, ns = sorted(raw.alpha.unique(), reverse=True), sorted(raw.n.unique())
    colours = dict(zip(ns, ["#C7A0B4", "#B0607F", VU_BURGUNDY]))
    x = np.linspace(-6, 6, 400)
    fig, axes = plt.subplots(len(tails), 4, figsize=(12.8, 3.2 * len(tails)), sharex=True,
                             sharey=True, squeeze=False)
    for row, a in zip(axes, tails):
        for ax, m in zip(row, MEASURES):
            ax.axvspan(-Z95, Z95, color=VU_LIGHT_GREY, alpha=0.35, lw=0)
            ax.plot(x, norm.pdf(x), color=VU_DARK_GREY, lw=1.5, ls="--")
            note = ["coverage"]
            for n in ns:
                z = raw[(raw.alpha == a) & (raw.n == n) & (raw.measure == m)].z_true
                density = gaussian_kde(np.clip(z, -8, 8), bw_method=0.25)
                ax.plot(x, density(x), color=colours[n], lw=2)
                note.append(f"n = {n}: {np.mean(np.abs(z) <= Z95):.0%}")
            ax.text(0.98, 0.97, "\n".join(note), transform=ax.transAxes, ha="right", va="top",
                    fontsize=8, linespacing=1.3)
            ax.set_title(f"{m}, a = {a:g}", loc="left", fontweight="bold", fontsize=10)
            ax.tick_params(labelbottom=True, labelleft=True)
    for ax in axes[-1]:
        ax.set_xlabel("(estimate − truth) / true asymptotic s.e.")
    axes[0, 0].set_ylim(0, 0.62)
    handles = [Line2D([], [], color=VU_DARK_GREY, ls="--", lw=1.5)]
    handles += [Line2D([], [], color=colours[n], lw=2.2) for n in ns]
    fig.legend(handles, ["ideal N(0,1): theorem holds"] + [f"n = {n}" for n in ns],
               loc="lower center", ncol=len(ns) + 1, bbox_to_anchor=(0.5, -0.07))
    fig.text(0.5, -0.13, "Errors divided by the TRUE asymptotic standard error of the theorem (as "
             "in Figures 2 and 5 of Debrauwer et al.).\nIf the asymptotic theory holds at this "
             "sample size, the curves match the dashed bell; share inside the grey band (top "
             "right) should be 95%.", ha="center", fontsize=9, linespacing=1.4)
    figure_title(fig, "Is the estimator asymptotically normal? (paper-style, true standard "
                      f"error), capital = true ES-{FIGURE_LEVEL * 100:g}")
    fig.tight_layout()
    save_figure(fig, HERE, "sim_densities")
    plt.close(fig)


def main():
    """Loads the saved results and draws all figures."""
    apply_style(**{"axes.titlesize": 11, "axes.edgecolor": VU_DARK_GREY, "lines.linewidth": 2.2,
                   "lines.markersize": 6})
    grid = pd.read_csv(HERE / "sim_grid.csv")
    student = pd.read_csv(HERE / "sim_student.csv")
    var_methods = pd.read_csv(HERE / "sim_var_bandwidth.csv")
    raw = pd.read_csv(HERE / "sim_raw_estimates.csv")
    for lang in ("en", "lt"):
        figure_winner_map(grid, "alpha", "$a$", "sim_winner_map", lang)
        figure_winner_map(student, "nu", "$\\nu$", "sim_winner_map_student", lang)
        figure_var_coverage(var_methods, lang)
    for n in sorted(grid.n.unique()):
        figure_price(grid, n)
    figure_student_price(student)
    figure_student_ratio(student)
    figure_coverage(grid, var_methods)
    figure_boxplots(raw)
    figure_densities(raw)


if __name__ == "__main__":
    main()
