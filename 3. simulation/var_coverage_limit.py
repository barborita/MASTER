"""
LIMIT OF THE COVERAGE OF THE VaR INTERVAL WITH THE PAPER'S DENSITY RULE
=======================================================================
Thesis, Chapter 4: Theorem 4.1, Example 4.2 with Figure 1, and Table 7 (Section 6.3).

The variance of the VaR estimator contains the density f(q) at the quantile q.
Debrauwer, Gijbels & Herrmann (2025, Section 6) estimate it with a kernel whose
bandwidth h is increased until the window [q - h, q + h] holds at least 10% of the
observations. Such a bandwidth does not go to 0 when n grows. It tends to the radius
h0 that solves
        F(q + h0) - F(q - h0) = 0.10,
so the density estimate tends to the smoothed density
        f_bar = E[ phi((q - X) / h0) / h0 ]          (phi = N(0, 1) density)
and not to f(q). The coverage of the 95% interval then tends to
        2 Phi(1.96 f(q) / f_bar) - 1                 (Theorem 4.1),
which is below 95% whenever f_bar > f(q). This is the case in the tail, because most
of the losses in the window lie to the left of q, where the density is higher.

Output
  var_coverage_limit.csv                 Table 7: the limit for Pareto losses next to
                                         the coverage in the simulation (needs
                                         sim_var_bandwidth.csv from simulation.py)
  graphs_lt/var_theorem_example_lt       Figure 1: the example with a = 3, C = ES-90
Run time: a few seconds.
"""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")                                # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.stats import norm  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1. thesis scripts"))    # the shared modules are there
from output_tools import (GRAPHS_LT, PAGE_STYLE, PAGE_WIDTH, VU_BURGUNDY,  # noqa: E402
                          VU_DARK_GREY, apply_style, lt_number, save_figure)

SHARE = 0.10             # the window must hold at least this share of the observations
Z = norm.ppf(0.975)      # 1.96, normal quantile of a 95% interval


def pareto_limit(a, tau):
    """Theorem 4.1 for Pareto losses, F(x) = 1 - x^(-a) for x >= 1, with the capital
    equal to the true ES at level tau. Returns a dictionary with
      p         VaR level that gives this capital (the same formula for every tau)
      q         the capital = true VaR at level p
      h0        limit of the bandwidth
      f_ratio   f(q) / f_bar, the true density divided by the limit of its estimate
      limit     limit of the coverage of the 95% interval"""
    p = 1 - (1 - tau) * (1 - 1 / a) ** a
    q = (1 - p) ** (-1 / a)

    def cdf(x):
        return 1 - max(x, 1.0) ** (-a)

    def pdf(x):
        return a * x ** (-a - 1) if x >= 1 else 0.0
    h0 = brentq(lambda h: cdf(q + h) - cdf(q - h) - SHARE, 1e-9, 1e3)
    f_bar = quad(lambda x: norm.pdf((q - x) / h0) / h0 * pdf(x), 1, np.inf, limit=400)[0]
    ratio = pdf(q) / f_bar
    return dict(p=p, q=q, h0=h0, f_ratio=ratio, limit=2 * norm.cdf(Z * ratio) - 1)


def limit_table():
    """Table 7: limit of Theorem 4.1 and the simulated coverage for each sample size."""
    sim = pd.read_csv(HERE / "sim_var_bandwidth.csv")
    sim = sim[sim.density == "paper rule"]
    rows = []
    for a in (4.0, 3.0, 2.5, 2.2, 2.0):
        for tau in (0.90, 0.95):
            simulated = sim[(sim.alpha == a) & (sim.level == tau)].sort_values("n")
            rows.append(dict(a=a, ES_level=tau, **pareto_limit(a, tau),
                             **{f"n={n}": c for n, c in zip(simulated.n, simulated.coverage)}))
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "var_coverage_limit.csv", index=False)
    print(table.round(4).to_string(index=False))
    difference = table.filter(like="n=").sub(table.limit, axis=0).abs()
    print(f"\nlargest |simulation - limit|: {difference.to_numpy().max():.3f} "
          f"(n = 20000: {difference['n=20000'].max():.3f})")


# ---------------------------------------------------------------------------
# FIGURE 1 (drawn directly in Lithuanian)
# ---------------------------------------------------------------------------
def theorem_figure(a=3.0, tau=0.90, n_ticks=300, n_interval=1000, seed=2026):
    """Three panels for Pareto(a), capital = true ES_tau:
    1 - simulated losses as ticks: few of them near the VaR;
    2 - the density, the 10% band, the true density f(q) and the limit f_bar
        of the paper's density estimate (1/ratio times too large);
    3 - the consequence: the correct 95% interval and the paper's interval."""
    example = pareto_limit(a, tau)
    p, q, h0, ratio = (example[k] for k in ("p", "q", "h0", "f_ratio"))
    f_q = a * q ** (-a - 1)
    f_bar = f_q / ratio
    half_true = Z * np.sqrt(p * (1 - p) / n_interval) / f_q
    half_rule = Z * np.sqrt(p * (1 - p) / n_interval) / f_bar
    x_min, x_max, y_max = 0.8, 7.0, 0.42
    with mpl.rc_context(PAGE_STYLE):
        fig, (rug, ax, ci) = plt.subplots(3, 1, figsize=(PAGE_WIDTH, 5.2), sharex=True,
                                          layout="constrained",
                                          gridspec_kw={"height_ratios": [0.5, 3.0, 1.0]})

        def band(axis):
            """Shade the 10% band and draw the VaR as a dotted line."""
            axis.axvspan(q - h0, q + h0, color=VU_BURGUNDY, alpha=0.10, lw=0)
            axis.axvline(q, color=VU_DARK_GREY, lw=0.8, ls=":")

        def title(axis, text):
            axis.set_title(text, loc="left", fontweight="bold", color=VU_BURGUNDY, pad=4)

        # panel 1: simulated losses, one tick per loss
        losses = np.random.default_rng(seed).pareto(a, n_ticks) + 1   # Pareto(a) sample
        band(rug)
        rug.vlines(losses[losses <= x_max], 0, 1, color=VU_DARK_GREY, lw=0.6)
        rug.set_ylim(0, 1)
        rug.set_yticks([])
        rug.grid(False)
        rug.spines["left"].set_visible(False)
        rug.tick_params(bottom=False)
        title(rug, f"1. Nuostoliai ({n_ticks} sumodeliuotų, brūkšnelis – vienas nuostolis): "
                   "prie VaR jų mažai")
        # panel 2: density, the 10% band, true density and the density the rule reports
        xs = np.linspace(1, x_max, 2000)
        band(ax)
        ax.plot(xs, a * xs ** (-a - 1), color=VU_DARK_GREY, lw=1.6)
        ax.plot([q - h0, q + h0], [f_bar, f_bar], color=VU_BURGUNDY, lw=1.6)
        for y, c in ((f_bar, VU_BURGUNDY), (f_q, VU_DARK_GREY)):
            ax.plot([q], [y], "o", color=c, ms=6, mec="white", mew=1.2, zorder=5)
        ax.annotate("", xy=(q, f_bar - 0.006), xytext=(q, f_q + 0.008),
                    arrowprops=dict(arrowstyle="->", color=VU_BURGUNDY, lw=1.0))
        ax.text(q + h0 + 0.12, f_bar, "tankis, kurį gauna straipsnio taisyklė:\n"
                + lt_number(1 / ratio, 1) + " karto per didelis", va="center")
        ax.text(q + 0.14, f_q + 0.014, "tikrasis tankis prie VaR", va="bottom")
        ax.text(q, y_max * 0.97, " VaR", va="top", ha="left")
        ax.text(q + h0 - 0.06, y_max * 0.80, "juosta, kurioje yra\n10% nuostolių",
                va="center", ha="right")
        ax.text(0.86, 0.13, "kairėje nuostolių\ndaug daugiau", va="center", ha="left")
        ax.text(1.95, y_max * 0.9, f"Pareto tankis ($a$ = {lt_number(a, 0)})\n"
                f"ties $x$ = 1 jis lygus {lt_number(a, 0)}", va="center")
        ax.set_ylim(0, y_max)
        ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
        ax.yaxis.set_major_formatter(lambda v, _: lt_number(v, 1))
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Nuostolių tankis")
        ax.tick_params(bottom=False)
        title(ax, "2. Straipsnio taisyklė tankį matuoja plačioje juostoje, "
                  "kur nuostolių daug daugiau")
        # panel 3: the consequence for the 95% interval
        ci.axvline(q, color=VU_DARK_GREY, lw=0.8, ls=":")
        for y, half, colour, text in (
                (0.70, half_true, VU_DARK_GREY, "teisingas 95% intervalas"),
                (0.25, half_rule, VU_BURGUNDY,
                 "straipsnio intervalas: " + lt_number(1 / ratio, 1) + " karto siauresnis")):
            ci.plot([q - half, q + half], [y, y], color=colour, lw=4, solid_capstyle="butt")
            ci.text(q + half_true + 0.15, y, text, va="center")
        ci.set_ylim(0, 1)
        ci.set_yticks([])
        ci.grid(False)
        ci.spines["left"].set_visible(False)
        ci.set_xlim(x_min, x_max)
        ci.set_xticks(range(1, 8))
        ci.set_xlabel("Nuostolis")
        title(ci, f"3. Todėl VaR intervalas gaunamas per siauras (imtis $n$ = {n_interval})")
        GRAPHS_LT.mkdir(exist_ok=True)
        save_figure(fig, GRAPHS_LT, "var_theorem_example_lt", lithuanian=False)
        plt.close(fig)
    print("Example 4.2: " + ", ".join(f"{k} = {v:.4f}" for k, v in example.items()))


if __name__ == "__main__":
    limit_table()
    apply_style()
    theorem_figure()
