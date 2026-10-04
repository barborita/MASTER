"""
THESIS ANALYSIS - all risk measures in one script
=================================================
Debrauwer, Gijbels & Herrmann (2025), "On a general class of functionals",
Electronic Journal of Statistics 19, 2456-2510.  Data: NOAA billion-dollar
disasters (events-US-1980-2024-Q4.csv, same folder as this script).

The five risk measures of the thesis, all members of the meanimile class:
  VaR        quantile loss, no distortion          (Corollary 3.12)
  ES         square loss, ES distortion (cliff)    (eq. 18)
  Extremile  square loss, K_tau distortion (ramp)  (eq. 18)
  PH         square loss, PH distortion (spike)    (eq. 18)
  Expectile  expectile loss, no distortion         (Cor. 3.14 = Holzmann-Klar, eq. 27)

Running it prints, in order:
  PART 1  Replication of the paper's Tables 6, 7 and 8
  PART 2  Same level, and matched capital for all five measures
  PART 3  Basel pair VaR-99 vs ES-97.5, and asymptotic vs bootstrap CIs
  PART 4  Capital-level sweep for all five measures (table)
and saves + shows two figures in Vilnius University colours:
  capital_sweep.pdf/.png   relative CI width vs capital level
  weight_shapes.pdf/.png   the weight shapes of the risk measures

Requirements:  pip install numpy pandas scipy matplotlib
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.stats import gaussian_kde

HERE = Path(__file__).parent
CSV_PATH = HERE / "events-US-1980-2024-Q4.csv"
CPI_2023, CPI_2024 = 304.702, 313.689      # CPI-U annual averages
Z = 1.96                                   # 95% normal quantile
B = 2000                                   # bootstrap resamples
GRID_MASS_MIN = 0.9      # distortions: reliable if >= 90% of the weight lies within the data
MIN_TAIL_OBS = 10        # VaR, expectile: reliable if >= 10 observations lie above it
                         # (both thresholds are own choices - state them in the thesis)
rng = np.random.default_rng(2026)          # fixed seed -> reproducible bootstrap


# ===========================================================================
# VU STYLE  (Vizualinio identiteto vadovas 2023, sections 1.8-1.9)
# ===========================================================================
VU_BURGUNDY, VU_PINK = "#78003F", "#E64164"
VU_DARK_GREY, VU_LIGHT_GREY = "#414141", "#DCDCDC"
SHOW_TITLES = True        # False for final thesis figures (caption replaces title)

# two lighter tints of the VU colours are added because five lines are needed;
# markers keep the lines distinguishable in black-and-white print
VU_MID_GREY, VU_BURGUNDY_TINT = "#8C8C8C", "#B0607F"
MEASURE_LOOK = {
    "VaR":       dict(color=VU_MID_GREY,      marker="D"),
    "ES":        dict(color=VU_BURGUNDY,      marker="o"),
    "Extremile": dict(color=VU_PINK,          marker="s"),
    "PH":        dict(color=VU_DARK_GREY,     marker="^"),
    "Expectile": dict(color=VU_BURGUNDY_TINT, marker="v"),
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
        fig.savefig(HERE / f"{name}.{ext}", dpi=300)
    print(f"saved {HERE / name}.pdf and .png")


def banner(text, width=72):
    print("\n" + "=" * width + f"\n{text}\n" + "=" * width)


# ===========================================================================
# DATA
# ===========================================================================
def load_events(path):
    """All events 1980-2023, cost in billions of 2023 dollars."""
    df = pd.read_csv(path, skiprows=2)            # two title lines on top
    df["year"] = df["Begin Date"] // 10000        # dates look like 19800410
    df = df[df["year"] <= 2023].copy()            # paper's window
    df["cost"] = df["CPI-Adjusted Cost"] / (CPI_2024 / CPI_2023) / 1000
    return df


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


def d_PH(u, t):
    """Entry 7, proportional hazard: flat, then unbounded spike. t >= 1."""
    return (1.0 / t) * (1.0 - u) ** (1.0 / t - 1.0)


def d_MINVAR(u, t):
    """Entry 8. Same family as the extremile (t_MINVAR + 1 = r)."""
    return (t + 1.0) * u ** t


def d_MAXVAR(u, t):
    """Entry 9. Same family as PH (t_PH = t_MAXVAR + 1)."""
    return (1.0 / (t + 1.0)) * (1.0 - u) ** (-t / (t + 1.0))


# distortion families: (density, lower and upper bound of the parameter)
# MINVAR and MAXVAR are kept only for the equivalence check in Part 2
FAMILIES = {
    "ES":        (d_ES,        0.0, 0.999),
    "Extremile": (d_extremile, 0.5, 0.99999),
    "PH":        (d_PH,        1.0, 500.0),
    "MINVAR":    (d_MINVAR,    0.0, 2000.0),
    "MAXVAR":    (d_MAXVAR,    0.0, 2000.0),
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
    """Standard error from eq. (18) with the empirical CDF plugged in."""
    x = np.sort(x)
    n = len(x)
    u = np.arange(1, n) / (n + 1)            # F_n on each gap [x_(i), x_(i+1))
    a = d(u, t) * np.diff(x)
    K = np.minimum.outer(u, u) - np.outer(u, u)
    return np.sqrt((a @ K @ a) / n)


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
    return ci(e_M(x, d_ES, t), se_eq18(x, d_ES, t))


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
# THE FIVE THESIS MEASURES, behind one common interface:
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
        se=lambda x, p: se_eq18(x, d, p),
        match=lambda x, target: calibrate(x, d, lo, hi_fn(x), target),
        check=lambda x, p: (grid_mass(len(x), d, p) >= GRID_MASS_MIN,
                            f"grid mass {grid_mass(len(x), d, p):.2f}"),
    )


def _tail_check(x, value):
    """Reliable if enough observations lie above the estimated value."""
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
    "PH": _distortion("PH"),
    "Expectile": dict(param="delta",
                      est=expectile_est,
                      se=expectile_se,
                      match=_expectile_match,
                      check=lambda x, p: _tail_check(x, expectile_est(x, p))),
}
THESIS_MEASURES = list(MEASURES)          # VaR, ES, Extremile, PH, Expectile


def evaluate(x, name, target, param=None):
    """Match measure `name` to the target capital and return its results.
    If `param` is given, it is used directly (e.g. ES at its own level)."""
    m = MEASURES[name]
    p = param if param is not None else m["match"](x, target)
    if p is None:
        return None
    est, se = m["est"](x, p), m["se"](x, p)
    ok, note = m["check"](x, p)
    return dict(param=p, est=est, lo=est - Z * se, hi=est + Z * se,
                rel_width=2 * Z * se / est, reliable=ok, note=note)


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
# PART 2 - SAME LEVEL, AND MATCHED CAPITAL FOR ALL FIVE MEASURES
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

    banner("PART 2C - EQUIVALENCE CHECK: MINVAR = extremile, MAXVAR = PH")
    target = e_M(x, d_ES, 0.85)
    for a, b in (("Extremile", "MINVAR"), ("PH", "MAXVAR")):
        widths = []
        for name in (a, b):
            d, lo, hi = FAMILIES[name]
            p = calibrate(x, d, lo, hi, target)
            widths.append(2 * Z * se_eq18(x, d, p) / e_M(x, d, p))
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
    res.to_csv(HERE / "capital_sweep.csv", index=False)

    banner("PART 4 - CAPITAL SWEEP: relative width at matched capital (* = unreliable)")
    show = res[np.isclose(res["level"] * 100 % 5, 0) | (res["level"] == 0.97)].copy()
    show["rel_width"] = [("n/a" if pd.isna(v) else f"{v:.0%}" + ("" if ok else "*"))
                         for v, ok in zip(show["rel_width"], show["reliable"])]
    table = show.pivot(index="level", columns="measure", values="rel_width")
    table.insert(0, "capital", show.groupby("level")["capital"].first().round(2))
    print(table[["capital"] + THESIS_MEASURES].to_string())
    print(f"full results: {HERE / 'capital_sweep.csv'}")
    return res


def figure_capital_sweep(res, n):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in THESIS_MEASURES:
        s = res[res["measure"] == name]
        ok = s["reliable"].astype(bool)
        look = MEASURE_LOOK[name]
        ax.plot(s["level"], s["rel_width"], color=look["color"], lw=1.2, ls=":")
        ax.plot(s["level"].where(ok), s["rel_width"].where(ok), color=look["color"],
                marker=look["marker"], markevery=5, label=name)
    ax.plot([], [], color=VU_DARK_GREY, lw=1.2, ls=":", label="unreliable")

    ax.set_xlabel("Capital requirement, expressed as the ES level giving the same capital")
    ax.set_ylabel("Relative width of 95% CI")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")

    es = res[res["measure"] == "ES"].sort_values("level")
    lev, cap = es["level"].to_numpy(), es["capital"].to_numpy()
    ax.spines["top"].set_visible(True)
    top = ax.secondary_xaxis("top", functions=(lambda l: np.interp(l, lev, cap),
                                               lambda c: np.interp(c, cap, lev)))
    top.set_xticks([4, 5, 6, 7, 9])
    top.set_xlabel("Capital ($bn, 2023)")
    ax.set_xlim(lev.min(), lev.max())
    ax.legend(loc="upper left", ncol=2)
    vu_title(ax, f"Statistical price of risk measures, severe storms (n = {n})")
    fig.tight_layout()
    vu_save(fig, "capital_sweep")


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
    p_ph = calibrate(x, d_PH, 1.0, 500.0, target)

    u = np.linspace(0.0005, 0.9995, 4000)
    curves = [(np.ones_like(u),          VU_DARK_GREY, ":",  1.5, "Mean (flat)"),
              (d_ES(u, 0.85),            VU_BURGUNDY,  "-",  2.2, "ES-85 (hard cut-off)"),
              (d_extremile(u, p_ext),    VU_PINK,      "--", 2.2,
               f"Extremile τ = {p_ext:.3f} (smooth ramp)"),
              (d_PH(u, p_ph),            VU_DARK_GREY, "-.", 2.2,
               f"PH τ = {p_ph:.3f} (unbounded spike)")]

    fig, ax = plt.subplots(figsize=(8, 5))
    for y, col, ls, lw, label in curves:
        ax.plot(u, y, color=col, ls=ls, lw=lw, label=label)
    ax.axvspan(last, 1, color=VU_LIGHT_GREY, alpha=0.8, lw=0)
    ax.axvline(last, color=VU_DARK_GREY, lw=0.8)
    ax.annotate(f"largest storm\nu = {n}/{n + 1}", xy=(last, 10.5), xytext=(0.80, 10.5),
                ha="right", va="center", fontsize=9,
                arrowprops=dict(arrowstyle="->", color=VU_DARK_GREY, lw=0.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 12)
    ax.set_xlabel("Position u in the sorted sample (0 = smallest, 1 = largest loss)")
    ax.set_ylabel("Weight d(u)")
    ax.legend(loc="upper left")
    vu_title(ax, f"Weight shapes at equal capital ({target:.2f} $bn, severe storms)")
    fig.tight_layout()
    vu_save(fig, "weight_shapes")


# ===========================================================================
# RUN EVERYTHING
# ===========================================================================
if __name__ == "__main__":
    df = load_events(CSV_PATH)
    x = np.sort(df.loc[df["Disaster"] == "Severe Storm", "cost"].to_numpy())

    part1(df, x)
    part2(x)
    part3(x)
    sweep = part4_sweep(x)

    vu_apply_style()
    banner("FIGURES")
    figure_capital_sweep(sweep, len(x))
    figure_weight_shapes(x)
    plt.show()          # both windows open at once; close them to finish