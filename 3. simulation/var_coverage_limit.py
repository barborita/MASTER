"""
LIMITING COVERAGE OF THE VaR INTERVAL UNDER THE PAPER'S DENSITY RULE
====================================================================
Thesis: chapter 4 "Straipsnio VaR intervalo padengimas" (Theorem 4.1, its
example and figure) and the table that compares the theorem with the
simulation (section 6.3 "VaR intervalas ir tankio ivertis").

The density rule of Debrauwer, Gijbels & Herrmann (2025, Section 6) enlarges
the kernel bandwidth until the window [q - h, q + h] holds at least 10% of
the observations.  The bandwidth then does NOT shrink as n grows: it tends to
the radius h0 solving  F(q + h0) - F(q - h0) = 0.10,  the density estimate
tends to the smoothed density
        f_bar = E[ (1/h0) * phi((q - X)/h0) ]        (phi = N(0,1) density)
instead of f(q), and the coverage of the 95% interval tends to
        2 * Phi(1.96 * f(q) / f_bar) - 1             (Theorem 4.1).

The script does two things:
  1. TABLE: evaluates that limit for the Pareto settings of the simulation and
     puts it next to the simulated coverage (sim_var_bandwidth.csv, written by
     simulation.py; rows with density == "paper rule")
                                     -> var_coverage_limit.csv   (thesis Table 6)
  2. FIGURE: the example after Theorem 4.1 (Pareto a = 3, capital = ES_0.90):
     why the paper's VaR interval is too narrow, in three panels
                                     -> graphs_lt/var_theorem_example_lt.png/.pdf

The table is saved in the folder where sim_var_bandwidth.csv is (normally
"3. simulation"), and the figure in MASTER/graphs_lt (if that folder does not
exist, in "3. simulation/graphs_lt"). The script finds these folders itself,
whether it is run from "1. thesis scripts" or from "3. simulation".

Program: Python 3.  Packages: numpy (arrays, random numbers), scipy (brentq =
root finding, quad = numerical integration, norm = normal distribution),
pandas (tables), matplotlib (figure).  Runtime: a few seconds.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")                       # draw to a file, no window needed
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

SHARE = 0.10          # the window must hold at least this share of the data
Z = norm.ppf(0.975)   # 1.96, the normal quantile of a 95% interval

# ---------------------------------------------------------------------------
# FOLDERS: the simulation results may be next to this script or in the
# neighbouring folder "3. simulation"; outputs go to the same folder.
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
CSV_NAME = "sim_var_bandwidth.csv"


def find_results_folder():
    """Folder that contains sim_var_bandwidth.csv (None if not found)."""
    for folder in (HERE, HERE.parent / "3. simulation", HERE / "3. simulation"):
        if (folder / CSV_NAME).exists():
            return folder
    hits = list(HERE.parent.rglob(CSV_NAME))
    return hits[0].parent if hits else None


# ---------------------------------------------------------------------------
# THEOREM 4.1 FOR PARETO
# ---------------------------------------------------------------------------
def pareto_limit(a, tau, share=SHARE):
    """Limit of the coverage for Pareto(a), F(x) = 1 - x^(-a) on [1, inf).
    The capital is the true ES at level tau; the VaR level p is matched to it.
    Returns p, q (true VaR), h0, f(q)/f_bar and the limiting coverage."""
    p = 1 - (1 - tau) * (1 - 1 / a) ** a          # matched VaR level: VaR_p = ES_tau
    q = (1 - p) ** (-1 / a)                       # true VaR
    cdf = lambda x: 0.0 if x < 1 else 1 - x ** (-a)
    pdf = lambda x: 0.0 if x < 1 else a * x ** (-a - 1)
    # h0: the window [q - h0, q + h0] has probability exactly `share`
    h0 = brentq(lambda h: cdf(q + h) - cdf(q - h) - share, 1e-9, 1e3)
    # f_bar: the density smoothed with a Gaussian kernel of bandwidth h0, at q
    f_bar = quad(lambda x: norm.pdf((q - x) / h0) / h0 * pdf(x), 1, np.inf, limit=400)[0]
    ratio = pdf(q) / f_bar
    return p, q, h0, ratio, 2 * norm.cdf(Z * ratio) - 1


# ---------------------------------------------------------------------------
# 1. TABLE: theorem limit next to the simulated coverage
# ---------------------------------------------------------------------------
def limit_table(folder):
    sim = pd.read_csv(folder / CSV_NAME)
    sim = sim[sim["density"] == "paper rule"]
    rows = []
    for a in (4.0, 3.0, 2.5, 2.2, 2.0):
        for tau in (0.90, 0.95):
            p, q, h0, ratio, lim = pareto_limit(a, tau)
            s = sim[(sim["alpha"] == a) & (sim["level"] == tau)].set_index("n")["coverage"]
            rows.append(dict(a=a, ES_level=tau, p=p, q=q, h0=h0, f_ratio=ratio,
                             limit=lim, **{f"n={n}": s[n] for n in sorted(s.index)}))
    res = pd.DataFrame(rows)
    res.to_csv(folder / "var_coverage_limit.csv", index=False)
    print(res.round(4).to_string(index=False))
    sim_cols = [c for c in res.columns if c.startswith("n=")]
    diff = res[sim_cols].sub(res["limit"], axis=0).abs()
    print(f"\nlargest |simulation - limit|: {diff.values.max():.3f} "
          f"(at n=20000: {diff['n=20000'].max():.3f})")
    print(f"saved {folder / 'var_coverage_limit.csv'}")


# ---------------------------------------------------------------------------
# 2. FIGURE: the example after Theorem 4.1 (in Lithuanian, 16 cm wide =
#    the text width of the thesis; include with width=\textwidth)
# ---------------------------------------------------------------------------
VU_BURGUNDY = "#78003F"
VU_DARK_GREY, VU_LIGHT_GREY = "#414141", "#DCDCDC"
PAGE_RC = {"font.family": "sans-serif",
           "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
           "font.size": 9, "axes.titlesize": 9.5, "text.color": VU_DARK_GREY,
           "axes.labelcolor": VU_DARK_GREY, "axes.edgecolor": VU_DARK_GREY,
           "xtick.color": VU_DARK_GREY, "ytick.color": VU_DARK_GREY,
           "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.linewidth": 0.6,
           "axes.spines.top": False, "axes.spines.right": False,
           "axes.grid": True, "grid.color": VU_LIGHT_GREY, "grid.linewidth": 0.5,
           "mathtext.fontset": "custom", "mathtext.rm": "sans",
           "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
           "mathtext.cal": "sans", "mathtext.sf": "sans", "pdf.fonttype": 42}


def lt(value, digits=2):
    """Number with a decimal comma, as Lithuanian requires (0.25 -> 0,25)."""
    return f"{value:.{digits}f}".replace(".", ",")


def theorem_figure(folder, a=3.0, tau=0.90, n_ticks=300, n_interval=1000, seed=2026):
    """Three panels for Pareto(a), capital = true ES_tau:
    1 - simulated losses as ticks: few of them near the VaR;
    2 - the density, the 10% band, the true density f(q) and the limit f_bar
        of the paper's density estimate (1/ratio times too large);
    3 - the consequence: the correct 95% interval and the paper's interval."""
    p, q, h0, ratio, limit = pareto_limit(a, tau)
    f_q = a * q ** (-a - 1)
    f_bar = f_q / ratio
    half_true = Z * np.sqrt(p * (1 - p) / n_interval) / f_q
    half_rule = Z * np.sqrt(p * (1 - p) / n_interval) / f_bar
    pdf = lambda x: np.where(x >= 1, a * np.maximum(x, 1.0) ** (-a - 1), 0.0)
    x_min, x_max, y_max = 0.8, 7.0, 0.42
    with mpl.rc_context(PAGE_RC):
        fig, (rug, ax, ci) = plt.subplots(3, 1, figsize=(6.3, 5.2), sharex=True,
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
        ax.plot(xs, pdf(xs), color=VU_DARK_GREY, lw=1.6)
        ax.plot([q - h0, q + h0], [f_bar, f_bar], color=VU_BURGUNDY, lw=1.6)
        for y, c in ((f_bar, VU_BURGUNDY), (f_q, VU_DARK_GREY)):
            ax.plot([q], [y], "o", color=c, ms=6, mec="white", mew=1.2, zorder=5)
        ax.annotate("", xy=(q, f_bar - 0.006), xytext=(q, f_q + 0.008),
                    arrowprops=dict(arrowstyle="->", color=VU_BURGUNDY, lw=1.0))
        ax.text(q + h0 + 0.12, f_bar, "tankis, kurį gauna straipsnio taisyklė:\n"
                + lt(1 / ratio, 1) + " karto per didelis", va="center")
        ax.text(q + 0.14, f_q + 0.014, "tikrasis tankis prie VaR", va="bottom")
        ax.text(q, y_max * 0.97, " VaR", va="top", ha="left")
        ax.text(q + h0 - 0.06, y_max * 0.80, "juosta, kurioje yra\n10% nuostolių",
                va="center", ha="right")
        ax.text(0.86, 0.13, "kairėje nuostolių\ndaug daugiau", va="center", ha="left")
        ax.text(1.95, y_max * 0.9, f"Pareto tankis ($a$ = {lt(a, 0)})\n"
                f"ties $x$ = 1 jis lygus {lt(a, 0)}", va="center")
        ax.set_ylim(0, y_max)
        ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: lt(v, 1)))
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
                 "straipsnio intervalas: " + lt(1 / ratio, 1) + " karto siauresnis")):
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
        out = folder.parent / "graphs_lt"          # MASTER/graphs_lt if it exists
        if not out.is_dir():
            out = folder / "graphs_lt"
        out.mkdir(exist_ok=True)
        for ext in ("png", "pdf"):
            fig.savefig(out / f"var_theorem_example_lt.{ext}", dpi=300)
        plt.close(fig)
    print(f"example: p = {p:.4f}, q = {q:.3f}, h0 = {h0:.3f}, f(q)/f_bar = {ratio:.3f}, "
          f"limit = {limit:.3f}")
    print(f"saved {out / 'var_theorem_example_lt'}.png and .pdf")


if __name__ == "__main__":
    folder = find_results_folder()
    if folder is None:
        folder = HERE
        print(f"{CSV_NAME} not found - run simulation.py first; only the figure is drawn")
    else:
        limit_table(folder)
    theorem_figure(folder)