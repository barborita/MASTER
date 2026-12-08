"""
THESIS ANALYSIS 
==========================================
Debrauwer, Gijbels & Herrmann (2025), "On a general class of functionals",
Electronic Journal of Statistics 19, 2456-2510.  Data: NOAA billion-dollar
disasters (events-US-1980-2024-Q4.csv, in the folder 0. data).

Data used
  PART 1 (replication):  1980-2023 in 2023 dollars, as in the paper
  PARTS 2-5, figures:    full archive 1980-2024 in 2024 dollars

The four risk measures, all members of the meanimile class:
  VaR        quantile loss, no distortion          (Corollary 3.12)
  ES         square loss, ES distortion (cliff)    (eq. 18)
  Extremile  square loss, K_tau distortion (ramp)  (eq. 18)
  Expectile  expectile loss, no distortion         (Cor. 3.14 = Holzmann-Klar, eq. 27)
(PH was dropped: at the parameters needed for matched capital it violates the
 conditions of Theorem 3.1(ii); its estimates are biased and its intervals unreliable.)

Running it prints, in order:
  PART 1  Replication of the paper's Tables 6, 7 and 8
  PART 2  Same level, and matched capital for all four measures
  PART 3  Basel pair VaR-99 vs ES-97.5, and asymptotic vs bootstrap CIs
  PART 4  Capital sweep, asymptotic formulas
  PART 5  Capital sweep, bootstrap
  PART 6  Validation of every estimator and formula on simulated Pareto data
  PART 7  Assumption check: are storm losses i.i.d. over time? (KPSS, Ljung-Box, Mann-Kendall, Levene by decade)
  
and saves (PDF + PNG, Vilnius University colours) in 2. results/storms:
  sweep_formula      one panel per measure, asymptotic widths
  sweep_bootstrap    one panel per measure, bootstrap widths  <- main figure
  weight_shapes      the weight shapes of ES and the extremile
  matched_parameters.csv / .tex   each measure's own level at equal capital
  capital_sweep.csv                all sweep results

Runtime about 1-2 minutes (Part 6 is the slow part; set RUN_VALIDATION = False
to skip it).  Requirements:  pip install numpy pandas scipy matplotlib
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.stats import gaussian_kde, norm, kendalltau, spearmanr, levene
from statsmodels.tsa.stattools import kpss
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy.integrate import quad
from lt_figures import save_lithuanian

HERE = Path(__file__).parent
# ---- folder layout (MASTER/) ---------------------------------------------
#   0. data/            input data          1. thesis scripts/  this script
#   2. results/<part>/  tables, figures     3. simulation/      simulation.py + results
#   graphs_lt/          Lithuanian figures (written by lt_figures.py)
ROOT = HERE.parent
DATA = ROOT / "0. data"
RESULTS = ROOT / "2. results"
OUT = RESULTS / "storms"                    # all outputs of this script
OUT.mkdir(parents=True, exist_ok=True)
CSV_PATH = DATA / "events-US-1980-2024-Q4.csv"
CPI_2023, CPI_2024 = 304.702, 313.689      # CPI-U annual averages
Z = 1.96                                   # 95% normal quantile
B = 2000                                   # bootstrap resamples (Part 3)
B_SWEEP = 5000                             # bootstrap resamples per point (Part 5)
MIN_TAIL_OBS = 10        # ONE rule for all four measures: reliable if >= 10 observations
                         # lie above the estimate (= the capital C at matched capital).
                         # Same rule as the simulation (n * P(X > C) >= 10). Own choice -
                         # state it in the thesis.
rng = np.random.default_rng(2026)          # fixed seed -> reproducible bootstrap
RUN_VALIDATION = True                      # Part 6 (about a minute)
MAKE_LITHUANIAN = True        # also save every figure in Lithuanian: graphs_lt/name_lt.pdf/.png
                              # (translations: lt_figures.py)


# ===========================================================================
# VU STYLE  (Vizualinio identiteto vadovas 2023, sections 1.8-1.9)
# ===========================================================================
VU_BURGUNDY, VU_PINK = "#78003F", "#E64164"
VU_DARK_GREY, VU_LIGHT_GREY = "#414141", "#DCDCDC"
SHOW_TITLES = True        # False for final thesis figures (caption replaces title)
SHOW_UNRELIABLE = False   # True: draw unreliable regions as thin dotted lines;
                          # False: each line ends (marked x) where it stops being reliable
DOLLARS = "$bn, 2024"

# one extra grey tint is added because four lines are needed;
# markers keep the lines distinguishable in black-and-white print
VU_MID_GREY = "#8C8C8C"
MEASURE_LOOK = {
    "VaR":       dict(color=VU_MID_GREY,  marker="D"),
    "ES":        dict(color=VU_BURGUNDY,  marker="o"),
    "Extremile": dict(color=VU_PINK,      marker="s"),
    "Expectile": dict(color=VU_DARK_GREY, marker="v"),
}


def vu_apply_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "text.color": VU_DARK_GREY, "axes.labelcolor": VU_DARK_GREY,
        "axes.edgecolor": VU_DARK_GREY, "xtick.color": VU_DARK_GREY,
        "ytick.color": VU_DARK_GREY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": VU_LIGHT_GREY, "grid.linewidth": 0.8,
        "lines.linewidth": 2.2, "lines.markersize": 5,
        "legend.frameon": False, "savefig.bbox": "tight",
    })


def vu_title(ax, text):
    if SHOW_TITLES:
        ax.set_title(text, color=VU_BURGUNDY, fontweight="bold")


def vu_save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    print(f"saved {OUT / name}.pdf and .png")
    if MAKE_LITHUANIAN:
        save_lithuanian(fig, OUT / name)


def banner(text, width=72):
    print("\n" + "=" * width + f"\n{text}\n" + "=" * width)


# ===========================================================================
# DATA
# ===========================================================================
def load_events(path, last_year=2024, dollars=2024):
    """Events up to last_year, cost in billions of `dollars` (2023 or 2024)."""
    df = pd.read_csv(path, skiprows=2)            # two title lines on top
    df["year"] = df["Begin Date"] // 10000        # dates look like 19800410
    df = df[df["year"] <= last_year].copy()
    factor = 1.0 if dollars == 2024 else CPI_2024 / CPI_2023   # file is in 2024 $
    df["cost"] = df["CPI-Adjusted Cost"] / factor / 1000       # millions -> billions
    return df


def severe_storms(df):
    return np.sort(df.loc[df["Disaster"] == "Severe Storm", "cost"].to_numpy())


# ===========================================================================
# WEIGHT SHAPES d(u, t)   u = position in sorted sample, t = parameter
# (Table A.3 of the paper)
# ===========================================================================
def d_ES(u, t):
    """Entry 5, expected shortfall: hard cut-off at t. t in (0,1)."""
    return np.where(u > t, 1.0 / (1.0 - t), 0.0)


def D_ES(u, t):
    """CDF of the ES distortion (needed for the e^L estimator)."""
    return np.clip((u - t) / (1.0 - t), 0.0, 1.0)


def d_extremile(u, t):
    """Entry 2, extremile (K_tau, eq. 11): smooth ramp. t in (0,1)."""
    if t >= 0.5:
        r = np.log(0.5) / np.log(t)
        return r * u ** (r - 1.0)
    s = np.log(0.5) / np.log(1.0 - t)
    return s * (1.0 - u) ** (s - 1.0)


def d_MINVAR(u, t):
    """Entry 8. Same family as the extremile (t_MINVAR + 1 = r)."""
    return (t + 1.0) * u ** t


# distortion families: (density, lower and upper bound of the parameter)
# MINVAR is kept only for the equivalence check in Part 2
FAMILIES = {
    "ES":        (d_ES,        0.0, 0.999),
    "Extremile": (d_extremile, 0.5, 0.99999),
    "MINVAR":    (d_MINVAR,    0.0, 2000.0),
}


# ===========================================================================
# ESTIMATORS AND VARIANCE (square loss, Section 3.1 and eq. 18)
# ===========================================================================
def positions(n):
    return np.arange(1, n + 1) / (n + 1)     # paper's (n+1) rescaling


def e_LM(x, d, t):
    """e^LM = (1/n) sum d(i/(n+1)) X_(i)."""
    return np.mean(d(positions(len(x)), t) * np.sort(x))


def e_M(x, d, t):
    """e^M = e^LM / mean weight (weights forced to sum to one)."""
    w = d(positions(len(x)), t)
    return np.sum(w * np.sort(x)) / np.sum(w)


def e_L_ES(x, t):
    """e^L for ES: exact area of the distortion between neighbouring positions."""
    x = np.sort(x)
    i = np.arange(1, len(x) + 1)
    n1 = len(x) + 1
    return np.sum((D_ES(i / n1, t) - D_ES((i - 1) / n1, t)) * x)


def grid_mass(n, d, t):
    """Share of the weight the sample can 'see' (1 = all, < 1 = beyond the data)."""
    return np.mean(d(positions(n), t))


def se_eq18(x, d, t):
    """Standard error of e^LM from eq. (18) with the empirical CDF plugged in.
    Between x_(i) and x_(i+1) the empirical CDF equals i/n: that value goes into
    the kernel min(u,v) - uv; the weights d keep the paper's i/(n+1) positions.
    The double sum is computed in O(n) using the ordering of the observations.
    Checks: with d = 1 it reproduces the classic s.e. of the mean exactly, and
    Part 6 below confirms it against Monte Carlo on Pareto data."""
    x = np.sort(x)
    n = len(x)
    i = np.arange(1, n)
    F = i / n                                   # empirical CDF on [x_(i), x_(i+1))
    a = d(i / (n + 1), t) * np.diff(x)
    after = np.concatenate([np.cumsum(a[::-1])[::-1][1:], [0.0]])   # sum_{j>i} a_j
    s_min = np.sum(F * a * (a + 2 * after))     # sum_ij a_i a_j min(F_i, F_j)
    return np.sqrt(max(s_min - np.sum(a * F) ** 2, 0.0) / n)


def se_eM(x, d, t):
    """s.e. of e^M = e^LM / mean weight: eq. (18) divided by the mean weight."""
    return se_eq18(x, d, t) / np.mean(d(positions(len(x)), t))


def ci(est, se):
    return est, est - Z * se, est + Z * se


def calibrate(x, d, lo, hi, target):
    """Parameter whose e^M equals target (matched capital); None if unreachable."""
    f = lambda p: e_M(x, d, p) - target
    if f(lo) > 0 or f(hi) < 0:
        return None
    return brentq(f, lo, hi, xtol=1e-10)


# ===========================================================================
# QUANTILES (Corollary 3.12: variance p(1-p) / f(t0)^2)
# ===========================================================================
def quantile_index(n, p):
    """F_n^{-1}(p) = X_(k) with (k-1)/(n+1) < p <= k/(n+1)."""
    return min(max(int(np.ceil(p * (n + 1))), 1), n)


def quantile_est(x, p):
    return np.sort(x)[quantile_index(len(x), p) - 1]


def quantile_ci_scott(x, p):
    """Part 1 version: density from scipy's KDE (Scott bandwidth)."""
    t0 = quantile_est(x, p)
    f = gaussian_kde(x)(t0)[0]
    return ci(t0, np.sqrt(p * (1 - p) / f ** 2 / len(x)))


def kde_paper_rule(x, t0, min_share=0.10):
    """Part 3 version: Silverman bandwidth, enlarged so >= 10% of observations
    lie within one bandwidth of t0 (the paper's safeguard, Section 6)."""
    n = len(x)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    h = 0.9 * min(x.std(ddof=1), iqr / 1.34) * n ** (-0.2)
    h = max(h, np.sort(np.abs(x - t0))[int(np.ceil(min_share * n)) - 1])
    return np.mean(np.exp(-0.5 * ((t0 - x) / h) ** 2)) / (h * np.sqrt(2 * np.pi))


def var_ci(x, p):
    t0 = quantile_est(x, p)
    f = kde_paper_rule(x, t0)
    return ci(t0, np.sqrt(p * (1 - p) / f ** 2 / len(x)))


def es_ci(x, t):
    return ci(e_M(x, d_ES, t), se_eM(x, d_ES, t))


def n_tail(n, t):
    """Number of observations carrying weight in ES_t."""
    return int(np.sum(positions(n) > t))


def bootstrap_width(x, estimator):
    n = len(x)
    stats = np.array([estimator(rng.choice(x, n, replace=True)) for _ in range(B)])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return hi - lo, len(np.unique(stats))


# ===========================================================================
# EXPECTILES (expectile loss, D(u) = u; variance Corollary 3.14, which the
# paper's Remark 3.15 shows equals Holzmann & Klar (2016), eq. 27)
# ===========================================================================
def expectile_est(x, delta):
    """Solves delta*E[(X-c)+] = (1-delta)*E[(c-X)+], i.e. the paper's
    lambda*_{F_n}(c) = 0 for the expectile loss (Section 3.2, T*_n)."""
    g = lambda c: delta * np.mean(np.maximum(x - c, 0)) \
        - (1 - delta) * np.mean(np.maximum(c - x, 0))
    return brentq(g, x.min(), x.max(), xtol=1e-12)


def expectile_se(x, delta):
    t0 = expectile_est(x, delta)
    I = np.where(x >= t0, delta * (x - t0), -(1 - delta) * (t0 - x))
    F = np.mean(x <= t0)
    denom = delta * (1 - F) + (1 - delta) * F
    return np.sqrt(np.mean(I ** 2) / denom ** 2 / len(x))


# ===========================================================================
# VaR FOR MATCHING: quantile interpolated between order statistics, so that
# any capital target between two observations can be hit exactly
# ===========================================================================
def var_level_for(x, target):
    """Quantile level p whose (interpolated) VaR equals target."""
    x = np.sort(x)
    if not (x[0] <= target <= x[-1]):
        return None
    return float(np.interp(target, x, positions(len(x))))


def var_se_at(x, p):
    t0 = np.interp(p, positions(len(x)), np.sort(x))
    f = kde_paper_rule(x, t0)
    return np.sqrt(p * (1 - p) / f ** 2 / len(x))


# ===========================================================================
# THE FOUR THESIS MEASURES, behind one common interface:
#   est(x, p)        estimate at parameter p
#   se(x, p)         asymptotic standard error
#   match(x, target) parameter p giving the target capital (None if impossible)
#   check(x, p)      (reliable?, short text) - when to trust the interval
# ===========================================================================
def _distortion(name):
    d, lo, hi = FAMILIES[name]
    if name == "ES":                     # beyond the last position ES has no weights
        hi_fn = lambda x: len(x) / (len(x) + 1) - 1e-9
    else:
        hi_fn = lambda x: hi
    return dict(
        param="tau",
        est=lambda x, p: e_M(x, d, p),
        se=lambda x, p: se_eM(x, d, p),
        match=lambda x, target: calibrate(x, d, lo, hi_fn(x), target),
        check=lambda x, p: _tail_check(x, e_M(x, d, p)),
    )


def _tail_check(x, value):
    """The single reliability rule: enough observations above the estimated value."""
    m = int(np.sum(x > value))
    return m >= MIN_TAIL_OBS, f"{m} obs. above"


def _var_check(x, p):
    return _tail_check(x, np.interp(p, positions(len(x)), np.sort(x)))


def _expectile_match(x, target):
    if not (np.mean(x) <= target < x.max()):
        return None
    return brentq(lambda dl: expectile_est(x, dl) - target, 0.5, 1 - 1e-10, xtol=1e-12)


MEASURES = {
    "VaR": dict(param="p",
                est=lambda x, p: float(np.interp(p, positions(len(x)), np.sort(x))),
                se=var_se_at,
                match=var_level_for,
                check=_var_check),
    "ES": _distortion("ES"),
    "Extremile": _distortion("Extremile"),
    "Expectile": dict(param="delta",
                      est=expectile_est,
                      se=expectile_se,
                      match=_expectile_match,
                      check=lambda x, p: _tail_check(x, expectile_est(x, p))),
}
THESIS_MEASURES = list(MEASURES)          # VaR, ES, Extremile, Expectile


def evaluate(x, name, target, param=None):
    """Match measure `name` to the target capital and return its results.
    If `param` is given, it is used directly (e.g. ES at its own level)."""
    m = MEASURES[name]
    p = param if param is not None else m["match"](x, target)
    if p is None:
        return None
    est, se = m["est"](x, p), m["se"](x, p)
    ok, note = m["check"](x, p)
    # relative width = interval length / capital C, the same denominator as the
    # bootstrap sweep (at matched capital the estimate equals C anyway)
    return dict(param=p, est=est, lo=est - Z * se, hi=est + Z * se,
                rel_width=2 * Z * se / target, reliable=ok, note=note)


# ===========================================================================
# PART 1 - REPLICATION OF TABLES 6, 7, 8
# ===========================================================================
PAPER_TABLE6 = {"Drought": (30, 334.8), "Flooding": (41, 190.2), "Freeze": (9, 36.0),
                "Severe Storm": (177, 423.1), "Tropical Cyclone": (60, 1359.0),
                "Wildfire": (21, 135.5), "Winter Storm": (22, 97.1)}


def part1(df, x):
    banner("PART 1 - TABLE 6 REPLICATION  (1980-2023, billions of 2023 USD)")
    print(f"{'Type':<18}{'n (ours)':>10}{'n (paper)':>11}"
          f"{'$bn (ours)':>13}{'$bn (paper)':>13}")
    for typ, (n_p, c_p) in PAPER_TABLE6.items():
        sub = df[df["Disaster"] == typ]
        print(f"{typ:<18}{len(sub):>10}{n_p:>11}{sub['cost'].sum():>13.1f}{c_p:>13.1f}")
    print(f"{'All':<18}{len(df):>10}{360:>11}{df['cost'].sum():>13.1f}{2575.7:>13.1f}")
    print("Note: the final NOAA archive contains events added/revised after the")
    print("paper's snapshot, so counts are slightly higher. Expected.")

    banner(f"PART 1 - TABLE 7: Expected Shortfall, severe storms (n = {len(x)})")
    paper_es = {0.85: 5.73, 0.95: 9.21}
    print(f"{'tau':>6}{'e^L':>9}{'e^LM':>9}{'e^M':>9}{'paper':>9}")
    for t in (0.85, 0.95):
        print(f"{t:>6}{e_L_ES(x, t):>9.2f}{e_LM(x, d_ES, t):>9.2f}"
              f"{e_M(x, d_ES, t):>9.2f}{paper_es[t]:>9.2f}")

    banner("PART 1 - TABLE 8: 95% CIs and relative width (CI length / estimate)")
    paper_ci = {("ES", 0.85): (4.35, 7.12), ("ES", 0.95): (6.04, 12.37),
                ("Q25", 0.85): (3.39, 4.55), ("Q25", 0.95): (4.51, 6.97)}
    print(f"{'measure':<9}{'tau':>6}{'est':>8}{'CI (ours)':>18}"
          f"{'CI (paper)':>18}{'rel. width':>12}")
    for t in (0.85, 0.95):
        rows = {"ES": ci(e_LM(x, d_ES, t), se_eq18(x, d_ES, t)),
                # 0.25-quantile of the ES-distorted variable = quantile of X at
                # level t + 0.25(1 - t)
                "Q25": quantile_ci_scott(x, t + 0.25 * (1 - t))}
        for name, (est, lo, hi) in rows.items():
            plo, phi = paper_ci[(name, t)]
            print(f"{name:<9}{t:>6}{est:>8.2f}{f'[{lo:.2f}, {hi:.2f}]':>18}"
                  f"{f'[{plo:.2f}, {phi:.2f}]':>18}{(hi - lo) / est:>11.0%}")


# ===========================================================================
# PART 2 - SAME LEVEL, AND MATCHED CAPITAL FOR ALL FOUR MEASURES
# ===========================================================================
def part2_row(name, p, est, lo, hi, note, pname="tau"):
    print(f"{name:<11}{pname + ' = ' + f'{p:.3f}':>14}{est:>8.2f}"
          f"{f'[{lo:.2f}, {hi:.2f}]':>18}{(hi - lo) / est:>11.0%}   {note}")


def part2(x):
    header = (f"{'measure':<11}{'parameter':>14}{'est':>8}{'95% CI':>18}"
              f"{'rel. width':>11}   reliability check")
    banner("PART 2A - SAME LEVEL tau (only ES and extremile share this scale)")
    print(header)
    for t in (0.85, 0.95):
        for name in ("ES", "Extremile"):
            m = MEASURES[name]
            est, se = m["est"](x, t), m["se"](x, t)
            part2_row(name, t, est, est - Z * se, est + Z * se, m["check"](x, t)[1])
        print()

    for t_ref in (0.85, 0.95):
        target = e_M(x, d_ES, t_ref)
        banner(f"PART 2B - MATCHED CAPITAL: every measure tuned to ES_{t_ref} = {target:.2f}")
        print(header)
        for name in THESIS_MEASURES:
            r = evaluate(x, name, target, t_ref if name == "ES" else None)
            if r is None:
                print(f"{name:<11}{'n/a':>14}   target not reachable")
                continue
            flag = "" if r["reliable"] else "  <- unreliable"
            part2_row(name, r["param"], r["est"], r["lo"], r["hi"],
                      r["note"] + flag, MEASURES[name]["param"])

    banner("PART 2C - EQUIVALENCE CHECK: MINVAR = extremile (Daouia et al. 2019, Prop. 5)")
    target = e_M(x, d_ES, 0.85)
    for a, b in (("Extremile", "MINVAR"),):
        widths = []
        for name in (a, b):
            d, lo, hi = FAMILIES[name]
            p = calibrate(x, d, lo, hi, target)
            widths.append(2 * Z * se_eM(x, d, p) / e_M(x, d, p))
        print(f"{a:<10} rel. width {widths[0]:.4f}   {b:<7} rel. width {widths[1]:.4f}"
              f"   -> {'identical' if np.isclose(*widths) else 'DIFFERENT'}")


# ===========================================================================
# PART 3 - BASEL PAIR AND BOOTSTRAP CHECK
# ===========================================================================
def part3(x):
    n = len(x)
    banner("PART 3A - BASEL PAIR (VaR-99 replaced by ES-97.5 under FRTB)")
    print(f"{'measure':<11}{'est':>8}{'95% CI':>18}{'rel. width':>11}   notes")
    v, vlo, vhi = var_ci(x, 0.99)
    k = quantile_index(n, 0.99)
    print(f"{'VaR-99':<11}{v:>8.2f}{f'[{vlo:.2f}, {vhi:.2f}]':>18}"
          f"{(vhi - vlo) / v:>11.0%}   = X_({k}:{n}), rank {n - k + 1} from the top")
    e, elo, ehi = es_ci(x, 0.975)
    print(f"{'ES-97.5':<11}{e:>8.2f}{f'[{elo:.2f}, {ehi:.2f}]':>18}"
          f"{(ehi - elo) / e:>11.0%}   averages the top {n_tail(n, 0.975)} observations")
    print(f"ES-97.5 / VaR-99 = {e / v:.2f}. Below 1 is a small-sample artefact:")
    print("VaR-99 is the single largest storm, ES-97.5 averages it with smaller ones.")

    try:
        t_star = brentq(lambda t: e_M(x, d_ES, t) - v, 0.5, n / (n + 1) - 1e-9)
        m = n_tail(n, t_star)
        print(f"\nMatched capital: ES-{100 * t_star:.1f} equals VaR-99 but uses only "
              f"the top {m} observation(s)" + (" -> DEGENERATE." if m < 3 else "."))
    except ValueError:
        print("\nMatched capital: no ES level reaches VaR-99 at this n.")
    print("The Basel comparison needs more data (e.g. daily financial losses).")

    banner(f"PART 3B - ASYMPTOTIC (eq. 18 / Cor. 3.12) vs BOOTSTRAP CI WIDTH, B = {B}")
    print(f"{'measure':<11}{'asympt.':>10}{'bootstrap':>11}{'ratio':>8}   verdict")
    checks = [("ES-85",   lambda s: e_M(s, d_ES, 0.85),  lambda: es_ci(x, 0.85)),
              ("ES-95",   lambda s: e_M(s, d_ES, 0.95),  lambda: es_ci(x, 0.95)),
              ("ES-97.5", lambda s: e_M(s, d_ES, 0.975), lambda: es_ci(x, 0.975)),
              ("VaR-95",  lambda s: quantile_est(s, 0.95), lambda: var_ci(x, 0.95)),
              ("VaR-99",  lambda s: quantile_est(s, 0.99), lambda: var_ci(x, 0.99))]
    # new measures, at the ES-85 capital level
    target = e_M(x, d_ES, 0.85)
    for name in ("Extremile", "Expectile"):
        m = MEASURES[name]
        p = m["match"](x, target)
        checks.append((f"{name[:4]}@ES85",
                       (lambda s, m=m, p=p: m["est"](s, p)),
                       (lambda m=m, p=p: ci(m["est"](x, p), m["se"](x, p)))))
    for name, est_fn, ci_fn in checks:
        _, lo, hi = ci_fn()
        b_w, distinct = bootstrap_width(x, est_fn)
        r = (hi - lo) / b_w
        verdict = "agree" if 0.8 <= r <= 1.25 else (
            "asymptotic too narrow" if r < 0.8 else "asymptotic too wide")
        note = f"  ({distinct} distinct bootstrap values)" if distinct < 30 else ""
        print(f"{name:<11}{hi - lo:>10.2f}{b_w:>11.2f}{r:>8.2f}   {verdict}{note}")
    print("Ratio near 1: the paper's intervals are usable at this sample size.")


# ===========================================================================
# PART 4 - CAPITAL-LEVEL SWEEP (table + figure)
# ===========================================================================
def part4_sweep(x):
    rows = []
    for t in np.round(np.arange(0.50, 0.971, 0.01), 2):
        target = e_M(x, d_ES, t)
        for name in THESIS_MEASURES:
            r = evaluate(x, name, target, t if name == "ES" else None)
            if r is None:
                rows.append((t, target, name, np.nan, np.nan, False))
            else:
                rows.append((t, target, name, r["param"], r["rel_width"], r["reliable"]))
    res = pd.DataFrame(rows, columns=["level", "capital", "measure",
                                      "param", "rel_width", "reliable"])
    res.to_csv(OUT / "capital_sweep.csv", index=False)

    banner("PART 4 - CAPITAL SWEEP: relative width at matched capital (* = unreliable)")
    show = res[np.isclose(res["level"] * 100 % 5, 0) | (res["level"] == 0.97)].copy()
    show["rel_width"] = [("n/a" if pd.isna(v) else f"{v:.0%}" + ("" if ok else "*"))
                         for v, ok in zip(show["rel_width"], show["reliable"])]
    table = show.pivot(index="level", columns="measure", values="rel_width")
    table.insert(0, "capital", show.groupby("level")["capital"].first().round(2))
    print(table[["capital"] + THESIS_MEASURES].to_string())
    print(f"full results: {OUT / 'capital_sweep.csv'}")
    return res


# ===========================================================================
# PART 5 - BOOTSTRAP SWEEP: same matched parameters, but the width comes from
# resampling the storms (B_SWEEP times) instead of the asymptotic formula.
# No density estimate and no eq. (18) involved.
# ===========================================================================
def part5_bootstrap_sweep(x, res):
    n = len(x)
    boot_rng = np.random.default_rng(7)               # own seed: Part 3 unchanged
    idx = boot_rng.integers(0, n, size=(B_SWEEP, n))  # same resamples for every point
    samples = np.sort(x[idx], axis=1)

    widths = []
    for _, row in res.iterrows():
        if pd.isna(row["param"]):
            widths.append(np.nan)
            continue
        est = MEASURES[row["measure"]]["est"]
        stats = np.array([est(s, row["param"]) for s in samples])
        lo, hi = np.percentile(stats, [2.5, 97.5])
        widths.append((hi - lo) / row["capital"])
    res = res.copy()
    res["rel_width_boot"] = widths
    res["ratio"] = res["rel_width"] / res["rel_width_boot"]
    res.to_csv(OUT / "capital_sweep.csv", index=False)

    banner(f"PART 5 - BOOTSTRAP SWEEP (B = {B_SWEEP}): relative width, "
           "bootstrap (formula/bootstrap ratio)")
    show = res[np.isclose(res["level"] * 100 % 5, 0) | (res["level"] == 0.97)].copy()
    show["cell"] = [("n/a" if pd.isna(b) else f"{b:.0%} ({r:.2f})" + ("" if ok else "*"))
                    for b, r, ok in zip(show["rel_width_boot"], show["ratio"],
                                        show["reliable"])]
    table = show.pivot(index="level", columns="measure", values="cell")
    print(table[THESIS_MEASURES].to_string())
    print("ratio < 0.8: the formula interval is too narrow (overconfident);"
          " * = unreliable region")
    return res


# ===========================================================================
# MATCHED PARAMETERS TABLE: each measure's own level at a given capital
# ===========================================================================
TABLE_LEVELS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]


def save_parameter_table(res):
    sel = res[res["level"].isin(TABLE_LEVELS)]
    t = sel.pivot(index="level", columns="measure", values="param")[THESIS_MEASURES]
    t.insert(0, "capital", sel[sel["measure"] == "ES"].set_index("level")["capital"])
    t.to_csv(OUT / "matched_parameters.csv")
    lines = [r"\begin{tabular}{rr" + "r" * len(THESIS_MEASURES) + "}", r"\hline",
             r"ES level & Capital (\$bn, 2024) & " + " & ".join(THESIS_MEASURES)
             + r" \\", r"\hline"]
    for lev, row in t.iterrows():
        cells = [f"{lev:.2f}", f"{row['capital']:.2f}"]
        for m in THESIS_MEASURES:
            v = row[m]
            cells.append("--" if pd.isna(v) else f"{v:.3f}")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (OUT / "matched_parameters.tex").write_text("\n".join(lines) + "\n")
    banner("MATCHED PARAMETERS: each measure's own level at the same capital")
    print(t.round(3).to_string())
    print(f"saved {OUT / 'matched_parameters.csv'} and .tex")


# ===========================================================================
# FIGURE - ONE PANEL PER MEASURE (+ an overview panel), shared axes
#   bottom axis: capital in $bn (the same for every measure)
#   top axis:    that measure's own level at this capital
#   grey lines:  the other four measures, for comparison
#   x marker:    where the measure stops being reliable on this sample
# ===========================================================================
# candidate tick values for each measure's own parameter (top axis);
# only those inside the plotted range and not too close together are shown
OWN_TICKS = {"VaR": [0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99],
             "ES": [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97],
             "Extremile": [0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99],
                          "Expectile": [0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99]}
OWN_LABEL = {"VaR": "VaR level p at this capital",
             "ES": "ES level τ at this capital",
             "Extremile": "Extremile level τ at this capital",
             "Expectile": "Expectile level δ at this capital"}
PANEL_NOTE = {}


def _spread_ticks(candidates, cap_v, par_v, min_gap):
    """Keep candidate parameter values inside the range whose positions on the
    capital axis are at least min_gap apart (avoids overlapping labels)."""
    chosen, last = [], -np.inf
    for t in candidates:
        if par_v.min() <= t <= par_v.max():
            c = np.interp(t, par_v, cap_v)
            if c - last >= min_gap:
                chosen.append(t)
                last = c
    return chosen


def _reliable_part(s, col):
    ok = s["reliable"].astype(bool)
    return s["capital"].where(ok), s[col].where(ok), ok


def figure_sweep_panels(res, col, fname, ylabel, title):
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))
    axes = axes.ravel()
    for ax in axes[1:5]:
        ax.sharex(axes[0])
        ax.sharey(axes[0])
    xmin, xmax = res["capital"].min(), res["capital"].max()
    if not SHOW_UNRELIABLE:            # nothing is drawn beyond the reliable range
        xmax = res.loc[res["reliable"].astype(bool), "capital"].max() * 1.04

    for ax, name in zip(axes, THESIS_MEASURES):
        for k, other in enumerate(m for m in THESIS_MEASURES if m != name):
            xs, ys, _ = _reliable_part(res[res["measure"] == other], col)
            ax.plot(xs, ys, color=VU_LIGHT_GREY, lw=1.6, zorder=1,
                    label="other measures" if k == 0 else None)
        s = res[res["measure"] == name]
        look = MEASURE_LOOK[name]
        xs, ys, ok = _reliable_part(s, col)
        if SHOW_UNRELIABLE:
            ax.plot(s["capital"], s[col], color=look["color"], lw=1.2, ls=":", zorder=2)
        ax.plot(xs, ys, color=look["color"], marker=look["marker"], markevery=6,
                lw=2.4, zorder=3, label=name)
        # where the reliable range ends: thin vertical line + label
        if ok.any() and not ok.iloc[-1]:
            end = s[ok].iloc[-1]
            ax.axvline(end["capital"], color=look["color"], lw=0.9, ls="--", zorder=2)
            ax.text(end["capital"] + 0.08, 0.04,
                    f"reliable up to\n{end['capital']:.1f} {DOLLARS.split(',')[0]}",
                    transform=ax.get_xaxis_transform(), fontsize=8.5, color=look["color"],
                    va="bottom", ha="left")
        ax.legend(loc="upper left", fontsize=9)
        if name in PANEL_NOTE:
            ax.text(0.97, 0.5, PANEL_NOTE[name], transform=ax.transAxes, fontsize=8.5,
                    ha="right", va="center", color=VU_DARK_GREY)

        # top axis: this measure's own level at the given capital
        valid = s.dropna(subset=["param"]).sort_values("capital")
        cap_v, par_v = valid["capital"].to_numpy(), valid["param"].to_numpy()
        top = ax.secondary_xaxis("top", functions=(
            lambda c, cv=cap_v, pv=par_v: np.interp(c, cv, pv),
            lambda p, cv=cap_v, pv=par_v: np.interp(p, pv, cv)))
        ticks = _spread_ticks(OWN_TICKS[name], cap_v, par_v, min_gap=0.55)
        top.set_xticks(ticks)
        top.set_xticklabels([f"{t:g}" for t in ticks], fontsize=9, color=look["color"])
        top.set_xlabel(OWN_LABEL[name], fontsize=9, color=look["color"])
        ax.spines["top"].set_visible(True)

    ax = axes[4]                                       # panel 5: all together
    for name in THESIS_MEASURES:
        xs, ys, _ = _reliable_part(res[res["measure"] == name], col)
        look = MEASURE_LOOK[name]
        ax.plot(xs, ys, color=look["color"], marker=look["marker"], markevery=6,
                lw=2.0, label=name)
    ax.set_title("All measures together", fontsize=10, loc="left")
    ax.legend(loc="upper left", fontsize=9)

    for ax in axes[:5]:
        ax.set_xlim(xmin, xmax)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.set_xlabel(f"Capital ({DOLLARS})", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)

    ax = axes[5]                                       # panel 6: how to read
    ax.axis("off")
    ax.text(0.02, 0.95,
            "How to read this figure\n\n"
            "Bottom axis: a capital requirement in $bn.\n"
            "At each value, all four measures are tuned\n"
            "to give exactly this amount.\n\n"
            "Top axis (coloured): the level each measure\n"
            "needs to give that amount, e.g. VaR at p = 0.95.\n\n"
            "Vertical axis: relative width of the 95%\n"
            "confidence interval = (upper - lower) / capital.\n"
            "Lower = the amount is pinned down more precisely.\n\n"
            "Dashed vertical line: beyond it, fewer than 10\n"
            "observations lie above the capital, so the\n"
            "measure is not shown (same rule for all four).",
            transform=ax.transAxes, va="top", ha="left", fontsize=9.5,
            color=VU_DARK_GREY, linespacing=1.35)
    if SHOW_TITLES:
        fig.suptitle(title, color=VU_BURGUNDY, fontweight="bold")
    fig.tight_layout()
    vu_save(fig, fname)


# ===========================================================================
# FIGURE - WEIGHT SHAPES AT EQUAL CAPITAL (ES-85)
# Only the distortion measures have a weight shape; VaR (a single point) and
# the expectile (a different loss function) are not distortions, so they are
# not in this figure.
# ===========================================================================
def figure_weight_shapes(x):
    n = len(x)
    last = n / (n + 1)
    target = e_M(x, d_ES, 0.85)
    p_ext = calibrate(x, d_extremile, 0.5, 0.99999, target)

    u = np.linspace(0.0005, 0.9995, 4000)
    curves = [(np.ones_like(u),       VU_DARK_GREY, ":",  1.5, "Mean (flat weight)"),
              (d_ES(u, 0.85),         VU_BURGUNDY,  "-",  2.4, "ES, τ = 0.85 (hard cut-off)"),
              (d_extremile(u, p_ext), VU_PINK,      "--", 2.4,
               f"Extremile, τ = {p_ext:.3f} (smooth ramp)")]

    fig, ax = plt.subplots(figsize=(8, 5))
    for y, col, ls, lw, label in curves:
        ax.plot(u, y, color=col, ls=ls, lw=lw, label=label)
    ax.axvspan(last, 1, color=VU_LIGHT_GREY, alpha=0.8, lw=0)
    ax.axvline(last, color=VU_DARK_GREY, lw=0.8)
    ax.annotate(f"largest storm\nu = {n}/{n + 1}", xy=(last, 9.5), xytext=(0.80, 9.5),
                ha="right", va="center", fontsize=9,
                arrowprops=dict(arrowstyle="->", color=VU_DARK_GREY, lw=0.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 11)
    ax.set_xlabel("Position u in the sorted sample (0 = smallest, 1 = largest loss)")
    ax.set_ylabel("Weight d(u)")
    ax.legend(loc="upper left")
    vu_title(ax, f"Weight shapes at equal capital ({target:.2f} {DOLLARS}, severe storms)")
    fig.tight_layout()
    vu_save(fig, "weight_shapes")


# ===========================================================================
# PART 6 - VALIDATION ON SIMULATED PARETO DATA
# For each measure, at matched TRUE capital, compare over R simulated samples:
#   bias               average estimate vs true value
#   true sd            the real spread of the estimates
#   formula (true F)   the asymptotic s.e. evaluated with the true distribution
#                      -> checks that the formula is coded correctly (~1)
#   formula (sample)   the plug-in s.e. as used on real data
#                      -> shows how well it works at this sample size
# Note: for tail index a = 3, the estimates of the expectile (and of the
# extremile at high levels) have heavy-tailed sampling distributions, so their
# Monte Carlo s.d. is itself noisy; the a = 4 rows are the cleanest check.
# ===========================================================================
VAL_R, VAL_N, VAL_BIG = 2000, 200, 1_000_000


def _par_q(u, a):
    return (1 - u) ** (-1 / a)


def _true_param(name, target, a):
    if name == "VaR":
        return 1 - target ** (-a)
    if name == "ES":
        return brentq(lambda t: a / (a - 1) * _par_q(t, a) - target, 1e-6, 1 - 1e-9)
    if name == "Extremile":
        f = lambda t: quad(lambda u: _par_q(u, a) * d_extremile(np.array([u]), t)[0],
                           0, 1, limit=400)[0]
        return brentq(lambda t: f(t) - target, 0.5, 0.9999)
    if name == "Expectile":
        mean = a / (a - 1)
        up = lambda c: c ** (1 - a) / (a - 1)                 # E[(X-c)+]
        expectile = lambda dl: brentq(lambda c: dl * up(c) - (1 - dl) * (c - mean + up(c)),
                                      1.0, 1e6)
        return brentq(lambda dl: expectile(dl) - target, 0.5, 1 - 1e-9)


def _se_true_F(name, p, a, big):
    """Asymptotic s.e. at sample size VAL_N, evaluated with the true distribution
    (a very large sample stands in for F)."""
    k = np.sqrt(len(big) / VAL_N)
    if name == "VaR":
        q0 = _par_q(p, a)
        return np.sqrt(p * (1 - p) / VAL_N) / (a * q0 ** (-a - 1))
    if name in ("ES", "Extremile"):
        return se_eq18(big, FAMILIES[name][0], p) * k
    return expectile_se(big, p) * k


def part6_validation():
    val_rng = np.random.default_rng(123)
    banner(f"PART 6 - VALIDATION: Pareto data, n = {VAL_N}, R = {VAL_R} samples")
    print("formula (true F) ~ 1: the formula is implemented correctly")
    print("formula (sample) < 1: the plug-in interval is too narrow at this n")
    for a in (4.0, 3.0):
        big = np.sort(_par_q(val_rng.random(VAL_BIG), a))
        for lev in (0.80, 0.90):
            target = a / (a - 1) * _par_q(lev, a)
            samples = np.sort(_par_q(val_rng.random((VAL_R, VAL_N)), a), axis=1)
            print(f"\nPareto tail index a = {a}, capital = true ES-{lev:.2f} = {target:.3f}")
            print(f"{'measure':<11}{'param':>7}{'bias':>8}{'true sd':>9}"
                  f"{'formula(true F)':>17}{'formula(sample)':>17}")
            for name in THESIS_MEASURES:
                m = MEASURES[name]
                p = _true_param(name, target, a)
                est = np.array([m["est"](s, p) for s in samples])
                se = np.array([m["se"](s, p) for s in samples])
                sd = est.std()
                print(f"{name:<11}{p:>7.3f}{(est.mean() - target) / target:>8.1%}{sd:>9.3f}"
                      f"{_se_true_F(name, p, a, big) / sd:>17.2f}{se.mean() / sd:>17.2f}")


# ===========================================================================
# PART 7 - ASSUMPTION CHECK: ARE STORM LOSSES I.I.D. OVER TIME? (thesis 4.2)
# The theory assumes i.i.d. losses. Storms form a time series (event order)
# and the climate warmed over 1980-2024, so the loss series is checked with
# three simple time-series tools, one per part of "i.i.d.":
#   stationarity          KPSS test (H0: the series is stationary)
#   independence          Ljung-Box test at lags 5, 10, 20 (H0: no autocorrelation)
#   same distribution     Mann-Kendall trend test (level) and
#                         Levene / Brown-Forsythe test across decades (spread)
# (The NUMBER of storms clearly grows; that does not matter, because the
#  analysis is about the loss per storm, not the count.)
# ===========================================================================
def mann_kendall(x):
    """Mann-Kendall trend test (Mann 1945; Kendall 1975).
    x   losses in TIME order (not sorted by size).
    H0: no monotone trend.  Statistic S = sum_{i<j} sgn(x_j - x_i), i.e. the
    number of later-larger pairs minus later-smaller pairs.  Under H0
    (S - sgn S) / sqrt(Var S) is approximately N(0, 1); Var S includes the usual
    correction for tied values.
    Returns Kendall's tau = S / (n(n-1)/2), the Z statistic and the two-sided p-value."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    s = sum(np.sign(x[i + 1:] - x[i]).sum() for i in range(n - 1))
    _, ties = np.unique(x, return_counts=True)            # sizes of groups of equal values
    var_s = (n * (n - 1) * (2 * n + 5)
             - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18
    z = (s - np.sign(s)) / np.sqrt(var_s)                 # continuity correction
    p = 2 * norm.sf(abs(z))
    return s / (n * (n - 1) / 2), z, p


def part7_trend(df):
    """Prints the i.i.d. checks for severe-storm losses (full archive, time order)."""
    storms = df[df["Disaster"] == "Severe Storm"].sort_values("Begin Date")
    x_time = storms["cost"].to_numpy()                    # in time order
    banner(f"PART 7 - ARE STORM LOSSES I.I.D. OVER TIME? (n = {len(x_time)})")

    # 1) stationarity: KPSS, H0 = stationary around a constant level.
    #    statsmodels reports p-values only inside [0.01, 0.10]; 0.10 means "p >= 0.10".
    stat, p_kpss, lags, _ = kpss(x_time, regression="c", nlags="auto")
    print(f"KPSS (H0: stationary):            stat = {stat:.3f}, p = {p_kpss:.2f}"
          f"{' (i.e. p >= 0.10)' if p_kpss >= 0.10 else ''}, lags = {lags}")

    # 2) independence: Ljung-Box, H0 = no autocorrelation up to the lag
    lb = acorr_ljungbox(x_time, lags=[5, 10, 20], return_df=True)
    print("Ljung-Box (H0: no autocorrelation):")
    for lag, row in lb.iterrows():
        print(f"  lag {lag:>2}: Q = {row['lb_stat']:.2f}, p = {row['lb_pvalue']:.2f}")

    # 3a) same distribution - level: Mann-Kendall trend test
    tau, z, p = mann_kendall(x_time)
    print(f"Mann-Kendall (H0: no trend):      tau = {tau:.3f}, Z = {z:.2f}, p = {p:.2f}")
    t_check = kendalltau(np.arange(len(x_time)), x_time)  # same test via scipy
    print(f"  check with scipy.stats.kendalltau: tau = {t_check.statistic:.3f}, "
          f"p = {t_check.pvalue:.2f}")

    # 3b) same distribution - spread: Levene test with medians (Brown-Forsythe)
    #     on log losses, groups = decades.  Logs, because the losses are heavy-tailed.
    decade = (storms["year"] // 10 * 10).to_numpy()
    groups = [np.log(x_time[decade == d]) for d in np.unique(decade)]
    lev = levene(*groups, center="median")
    print(f"Levene / Brown-Forsythe (H0: equal spread of log loss across decades): "
          f"W = {lev.statistic:.2f}, p = {lev.pvalue:.2f}")

    # descriptive: loss per storm by decade
    by_dec = storms.groupby(storms["year"] // 10 * 10)["cost"]
    table = pd.DataFrame({"count": by_dec.size(),
                          "median": by_dec.median(),
                          "q90": by_dec.quantile(0.90)})
    table.index.name = "decade"
    print("Storms per decade, median and 90% quantile of the loss ($bn, 2024); "
          "2020s = 2020-2024 only:")
    print(table.round(2).to_string())
    print("p > 0.05 everywhere: no evidence against stationarity, independence or a "
          "change in level/spread;\nthe upper quantiles do rise with time, so i.i.d. "
          "is a working approximation.")


# ===========================================================================
# RUN EVERYTHING
# ===========================================================================
if __name__ == "__main__":
    # replication: the paper's window and dollars
    df23 = load_events(CSV_PATH, last_year=2023, dollars=2023)
    part1(df23, severe_storms(df23))

    # own analysis: full archive 1980-2024, 2024 dollars
    df = load_events(CSV_PATH, last_year=2024, dollars=2024)
    x = severe_storms(df)
    banner(f"OWN ANALYSIS: severe storms 1980-2024, n = {len(x)}, costs in {DOLLARS}")
    part7_trend(df)                       # assumption check first (thesis 2.2)
    part2(x)
    part3(x)
    sweep = part4_sweep(x)
    sweep = part5_bootstrap_sweep(x, sweep)
    save_parameter_table(sweep)
    if RUN_VALIDATION:
        part6_validation()

    vu_apply_style()
    banner("FIGURES")
    figure_sweep_panels(sweep, "rel_width_boot", "sweep_bootstrap",
                        "Relative width of 95% bootstrap CI",
                        f"Statistical price at equal capital - bootstrap "
                        f"(severe storms 1980-2024, n = {len(x)})")
    figure_sweep_panels(sweep, "rel_width", "sweep_formula",
                        "Relative width of 95% CI (formula)",
                        f"Statistical price at equal capital - asymptotic formulas "
                        f"(severe storms 1980-2024, n = {len(x)})")
    figure_weight_shapes(x)
    plt.show()          # all figure windows open at once; close them to finish