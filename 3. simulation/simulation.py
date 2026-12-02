"""
SIMULATION STUDY - statistical price of risk measures with known truth
======================================================================
Companion to the storm analysis. Self-contained: it does not need the NOAA
data or any other file.

Why simulate: on real data the true risk measures are unknown, so precision
can only be *estimated*. Here samples are drawn from distributions whose true
values are known exactly, so the real precision, bias and the actual coverage
of the confidence intervals can be measured.

PART A  Replication of Danielsson & Zhou (2016), Table 1
        Student-t losses, VaR and ES at the same level, ratio estimate / truth.
PART B  Main grid at matched capital (the thesis question)
        Pareto losses, tail index a in {4, 3, 2.5, 2.2, 2},
        n in {200, 1000, 5000}, capital = true ES at tau in
        {0.80, 0.90, 0.95, 0.975, 0.99}. Each measure (VaR, ES, extremile,
        expectile) is set to the TRUE level giving that capital; over R samples:
          true relative width  spread of the estimates around the truth
                               (2.5%-97.5%) / true capital  <- the real price
          bias                 mean estimate / truth - 1
          formula coverage     share of the paper's 95% intervals containing
                               the truth (should be 95%)
          formula width        average relative width the formula reports
PART C  Bootstrap coverage on a subset of settings (slow)
PART D  Why does the VaR interval fail? Its variance p(1-p)/f(q)^2 needs the
        density f at the quantile. Coverage with three choices of f:
          paper rule   Silverman bandwidth enlarged so >= 10% of the data lie
                       within it (as in the paper's Section 6)
          Silverman    the standard bandwidth, shrinking as n grows
          Hall-Sheather the sparsity 1/f from two nearby order statistics,
                       window shrinking like n^(-1/3)  <- used as the corrected VaR
          true f       the exact Pareto density (no estimation at all)
        VAR_SE_METHOD selects which VaR standard error the other parts use.

PART E  Paper-style view (as in Section 4 of Debrauwer et al.): for a few
        representative settings, all R estimates are kept, so their whole
        distribution can be shown:
          sim_boxplots   estimate / truth for the four measures (like the
                         paper's Figure 3 and Danielsson & Zhou's ratio)
          sim_densities          error / TRUE asymptotic s.e. against N(0,1):
                                 does the theorem's normality hold at this n?
                                 (exactly as the paper's Figures 2 and 5)
          sim_densities_plugin   error / s.e. ESTIMATED from the sample:
                                 does the interval a practitioner computes work?
          sim_table_bias_sd_rmse.csv / .tex   bias, s.d., RMSE, coverage

PART F  Student-t losses with nu in {6, 4, 3} degrees of freedom (tail index = nu;
        3 lies below and 4, 6 above the threshold 3.64 of the Pareto theorem),
        same design as Part B. Pareto has no body and an exact power tail; the
        t is two-sided with an approximate power tail, like the S&P 500 GARCH
        residuals (nu = 4 gives almost the same matched levels as the S&P data).
        Besides the simulated true width, the asymptotic formula of the paper
        evaluated at the TRUE t distribution is stored (theory_rel_width), and
        the width ratios are compared with the Pareto limits for a = nu.
          sim_student.csv, sim_student_widths.tex, sim_student_ratios.tex
          sim_student_price   true price per nu and n (markers) + formula (dashed)
          sim_student_ratio   ES/VaR and expectile/ES: simulation vs formula vs
                              Pareto theorem

"Beyond the data": settings where fewer than MIN_EXPECTED_OBS observations are
expected above the capital (n * P(X > capital) < 10) are drawn with hollow
markers and dotted lines, and shaded in the winner map - the same reliability
rule as in the storm analysis.

Figure 2 of the thesis (sim_var_coverage) and the two winner maps are drawn at
the page size (16 cm wide) directly in English and in Lithuanian; the
Lithuanian copies are graphs_lt/sim_var_coverage_lt.png,
graphs_lt/sim_winner_map_lt.png and graphs_lt/sim_winner_map_student_lt.png
in MASTER/graphs_lt (or "3. simulation/graphs_lt" if MASTER/graphs_lt does not
exist).

MAIN THESIS FIGURES (in this order):
  sim_boxplots       Q1: true precision of each measure at matched capital
  sim_winner_map     Q1: which measure is most precise, per tail index and level
  sim_densities      Q2: is each estimator approximately normal? (true s.e.,
                         as in the paper's Figures 2 and 5)
  sim_coverage       Q2: do the 95% intervals computed from one sample work?
  sim_var_coverage   Q2: why the VaR interval needs a different density estimate
Appendix: sim_price_n200/1000/5000 (full detail behind the winner map);
optional: sim_densities_plugin (set SHOW_PLUGIN_DENSITIES = True).

Outputs (in this script's folder):
  sim_dz_table1.csv, sim_grid.csv, sim_bootstrap.csv, sim_var_bandwidth.csv
  sim_price_n{200,1000,5000}   true statistical price, one panel per a
  sim_winner_map               most precise measure per setting (ties within 5%)
  sim_winner_map_student       the same for Student-t (Part F)
  sim_coverage                 coverage of the paper's intervals
  sim_var_coverage             Part D: VaR coverage for three density choices
  sim_boxplots, sim_densities  Part E: paper-style figures
  sim_raw_estimates.csv, sim_table_bias_sd_rmse.csv/.tex  Part E data

Results are saved after every setting; a rerun skips everything already in the
CSVs. PLOT_ONLY = True redraws all figures from the CSVs in seconds.
Run long jobs with:   caffeinate -i python3 simulation.py
Requirements:         pip install numpy pandas scipy matplotlib
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.stats import t as student_t
from concurrent.futures import ProcessPoolExecutor
import sys

HERE = Path(__file__).parent


def _find_lt_figures():
    """lt_figures.py (the Lithuanian translations) may sit next to this script,
    in "1. thesis scripts" or elsewhere in the MASTER folder: put its folder on
    the import path. Returns False if it is nowhere to be found."""
    for folder in (HERE, HERE.parent / "1. thesis scripts", HERE.parent):
        if (folder / "lt_figures.py").exists():
            sys.path.insert(0, str(folder))
            return True
    for path in HERE.parent.rglob("lt_figures.py"):
        sys.path.insert(0, str(path.parent))
        return True
    return False


if _find_lt_figures():
    from lt_figures import save_lithuanian
else:
    save_lithuanian = None
    print("lt_figures.py not found: the Lithuanian copies of the other figures are "
          "skipped (Figure 2 and the winner maps are still saved in Lithuanian).")

Z = 1.96

# --------------------------- settings --------------------------------------
PLOT_ONLY = False           # True: no computation, redraw figures from the CSVs
SHOW_FIGURE_WINDOWS = False # True: also open the figures in windows at the end
                            # (the script then waits until you close them)
SHOW_PLUGIN_DENSITIES = False   # optional extra figure, see docstring
MAKE_LITHUANIAN = True        # also save every figure in Lithuanian: graphs_lt/name_lt.pdf/.png
                              # (translations: lt_figures.py)
QUICK_TEST = False          # True: tiny run (R = 100) to check everything works
R = 100 if QUICK_TEST else 2000
ALPHAS = [4.0, 3.0, 2.5, 2.2, 2.0]
NS = [200, 1000, 5000]
LEVELS = [0.80, 0.90, 0.95, 0.975, 0.99]

DZ_S = 200 if QUICK_TEST else 10_000          # D&Z used 2*10^7; 10^4 is enough
DZ_SETTINGS = [(n, nu, p) for n in (300, 1000, 12_500) for nu in (2.5, 5.0)
               for p in (0.99, 0.90)]

RUN_BOOTSTRAP = True        # Part C (about an hour; set False to skip)
BOOT_R, BOOT_B = (30, 50) if QUICK_TEST else (300, 300)
BOOT_SETTINGS = [(a, n, lev) for a in (3.0, 2.5) for n in (200, 1000)
                 for lev in (0.90, 0.95)]

RUN_VAR_BANDWIDTH = True    # Part D (a few minutes)
VARBW_NS = [200, 1000] if QUICK_TEST else [200, 1000, 5000, 20_000]
VARBW_LEVELS = [0.90, 0.95]

VAR_SE_METHOD = "hall_sheather"   # VaR standard error: "hall_sheather" (corrected)
                                  # or "paper" (kernel density, min. 10% of data in window)
RUN_PAPER_STYLE = True      # Part E: raw estimates for paper-style figures (minutes)
PS_ALPHAS = [4.0, 2.5]      # a light tail and a storm-like tail
PS_NS = [200, 1000] if QUICK_TEST else [200, 1000, 5000]
PS_LEVELS = [0.90, 0.975]   # figures use the first; the table shows both

RUN_STUDENT = True          # Part F: Student-t losses (is the Pareto ranking general?)
STUDENT_NUS = [6.0, 4.0, 3.0]   # degrees of freedom = tail index (3 < 3.64 < 4 < 6)
STUDENT_NS = [200, 1000] if QUICK_TEST else [200, 1000, 5000]
STUDENT_LEVELS = LEVELS

MIN_EXPECTED_OBS = 10       # "beyond the data" if fewer observations expected above
TIE_REL = 0.05              # winner map: best two within 5% count as a tie
WORKERS = max(1, (os.cpu_count() or 2) - 2)   # leave two cores free
MEASURES_ORDER = ["VaR", "ES", "Extremile", "Expectile"]


# ===========================================================================
# ESTIMATORS AND STANDARD ERRORS (same as thesis_analysis.py, validated there)
# ===========================================================================
def positions(n):
    return np.arange(1, n + 1) / (n + 1)


def d_ES(u, t):
    return np.where(u > t, 1.0 / (1.0 - t), 0.0)


def d_extremile(u, t):                       # t >= 0.5
    r = np.log(0.5) / np.log(t)
    return r * u ** (r - 1.0)


def e_M(xs, d, t):
    w = d(positions(len(xs)), t)
    return np.sum(w * xs) / np.sum(w)


def se_eq18(xs, d, t):
    n = len(xs)
    i = np.arange(1, n)
    F = i / n
    a = d(i / (n + 1), t) * np.diff(xs)
    after = np.concatenate([np.cumsum(a[::-1])[::-1][1:], [0.0]])
    s_min = np.sum(F * a * (a + 2 * after))
    return np.sqrt(max(s_min - np.sum(a * F) ** 2, 0.0) / n)


def se_eM(xs, d, t):
    return se_eq18(xs, d, t) / np.mean(d(positions(len(xs)), t))


def var_est(xs, p):
    return float(np.interp(p, positions(len(xs)), xs))


def kde_at(xs, t0, min_share=0.10):
    n = len(xs)
    iqr = np.subtract(*np.percentile(xs, [75, 25]))
    h = 0.9 * min(xs.std(ddof=1), iqr / 1.34) * n ** (-0.2)
    h = max(h, np.partition(np.abs(xs - t0), int(np.ceil(min_share * n)) - 1)
            [int(np.ceil(min_share * n)) - 1])
    return np.mean(np.exp(-0.5 * ((t0 - xs) / h) ** 2)) / (h * np.sqrt(2 * np.pi))


def var_se(xs, p):
    """Paper-style s.e.: kernel density at the VaR, window >= 10% of the data."""
    return np.sqrt(p * (1 - p) / len(xs)) / kde_at(xs, var_est(xs, p))


def var_se_hall_sheather(xs, p):
    """Corrected s.e.: Corollary 3.12 with the sparsity 1/f estimated from two
    nearby order statistics, [VaR(p+h) - VaR(p-h)] / (2h), with the Hall-Sheather
    (1988) bandwidth h, which shrinks like n^(-1/3)."""
    from scipy.stats import norm
    n = len(xs)
    q = norm.ppf(p)
    h = n ** (-1 / 3) * norm.ppf(0.975) ** (2 / 3) \
        * (1.5 * norm.pdf(q) ** 2 / (2 * q ** 2 + 1)) ** (1 / 3)
    lo, hi = max(p - h, 1 / (n + 1)), min(p + h, n / (n + 1))
    sparsity = (var_est(xs, hi) - var_est(xs, lo)) / (hi - lo)
    return np.sqrt(p * (1 - p) / n) * sparsity


def expectile_est(xs, delta):
    g = lambda c: delta * np.mean(np.maximum(xs - c, 0)) \
        - (1 - delta) * np.mean(np.maximum(c - xs, 0))
    return brentq(g, xs[0], xs[-1], xtol=1e-12)


def expectile_se(xs, delta, t0=None):
    t0 = expectile_est(xs, delta) if t0 is None else t0
    I = np.where(xs >= t0, delta * (xs - t0), -(1 - delta) * (t0 - xs))
    F = np.mean(xs <= t0)
    return np.sqrt(np.mean(I ** 2) / (delta * (1 - F) + (1 - delta) * F) ** 2 / len(xs))


def estimate_and_se(name, xs, p):
    """Estimate and its asymptotic s.e. for a SORTED sample xs."""
    if name == "VaR":
        se = var_se_hall_sheather(xs, p) if VAR_SE_METHOD == "hall_sheather" else var_se(xs, p)
        return var_est(xs, p), se
    if name == "ES":
        return e_M(xs, d_ES, p), se_eM(xs, d_ES, p)
    if name == "Extremile":
        return e_M(xs, d_extremile, p), se_eM(xs, d_extremile, p)
    t0 = expectile_est(xs, p)
    return t0, expectile_se(xs, p, t0)


def estimate_only(name, xs, p):
    if name == "VaR":
        return var_est(xs, p)
    if name == "ES":
        return e_M(xs, d_ES, p)
    if name == "Extremile":
        return e_M(xs, d_extremile, p)
    return expectile_est(xs, p)


# ===========================================================================
# PARETO(a) ON [1, inf): TRUE VALUES AND MATCHED PARAMETERS
# ===========================================================================
def pareto_q(u, a):
    return (1 - u) ** (-1 / a)


def true_es(t, a):
    return a / (a - 1) * pareto_q(t, a)


def true_extremile(t, a):
    r = np.log(0.5) / np.log(t)
    # substitute u = 1 - s: integrand r (1-s)^(r-1) s^(-1/a), integrable at s = 0
    return quad(lambda s: r * (1 - s) ** (r - 1) * s ** (-1 / a), 0, 1,
                limit=500, points=[1e-6, 1e-4, 1e-2])[0]


def true_expectile(delta, a):
    mean = a / (a - 1)
    up = lambda c: c ** (1 - a) / (a - 1)                     # E[(X-c)+], c >= 1
    return brentq(lambda c: delta * up(c) - (1 - delta) * (c - mean + up(c)), 1.0, 1e9)


def expected_obs_above(alpha, n, level):
    """n * P(X > capital) for Pareto(alpha), capital = true ES at `level`."""
    capital = true_es(level, alpha)
    return n * capital ** (-alpha)


def true_param(name, capital, a):
    """Each measure's TRUE parameter giving the target capital."""
    if name == "VaR":
        return 1 - capital ** (-a)
    if name == "ES":
        return brentq(lambda t: true_es(t, a) - capital, 1e-9, 1 - 1e-12)
    if name == "Extremile":
        hi = 0.99999
        while true_extremile(hi, a) < capital:
            hi = 1 - (1 - hi) / 10
        return brentq(lambda t: true_extremile(t, a) - capital, 0.5, hi, xtol=1e-12)
    return brentq(lambda d: true_expectile(d, a) - capital, 0.5, 1 - 1e-12, xtol=1e-14)


# ===========================================================================
# STUDENT-t WITH nu DEGREES OF FREEDOM: TRUE VALUES (Part F)
# Standard t (location 0, scale 1); losses are the positive values. Its tail
# index equals nu, so nu plays the role of the Pareto a.
# ===========================================================================
def t_upper_partial(e, nu):
    """E[(X - e)+] = (nu + e^2) / (nu - 1) * f(e) - e * P(X > e)."""
    return (nu + e * e) / (nu - 1) * student_t.pdf(e, nu) - e * student_t.sf(e, nu)


def t_true_es(tau, nu):
    q = student_t.ppf(tau, nu)
    return student_t.pdf(q, nu) / (1 - tau) * (nu + q ** 2) / (nu - 1)


def t_true_extremile(tau, nu):
    """E[max of r draws] = int_0^1 Q(v^(1/r)) dv  (substitution v = u^r)."""
    r = np.log(0.5) / np.log(tau)
    return quad(lambda v: student_t.ppf(v ** (1 / r), nu), 0, 1, limit=500)[0]


def t_true_expectile(delta, nu):
    """Root of delta E[(X-e)+] = (1-delta) E[(e-X)+], with E[(e-X)+] = e + E[(X-e)+]
    because the mean is 0."""
    g = lambda e: delta * t_upper_partial(e, nu) - (1 - delta) * (e + t_upper_partial(e, nu))
    hi = 10.0
    while g(hi) > 0:
        hi *= 10
    return brentq(g, 0.0, hi, xtol=1e-12)


def t_true_param(name, capital, nu):
    """Each measure's TRUE parameter giving the target capital (Student-t)."""
    if name == "VaR":
        return student_t.cdf(capital, nu)
    if name == "ES":
        return brentq(lambda t: t_true_es(t, nu) - capital, 0.01, 1 - 1e-12, xtol=1e-14)
    if name == "Extremile":
        hi = 0.99999
        while t_true_extremile(hi, nu) < capital:
            hi = 1 - (1 - hi) / 10
        return brentq(lambda t: t_true_extremile(t, nu) - capital, 0.5, hi, xtol=1e-12)
    return brentq(lambda d: t_true_expectile(d, nu) - capital, 0.5, 1 - 1e-12, xtol=1e-14)


def t_asymptotic_sd(name, param, nu):
    """Asymptotic s.d. of sqrt(n) (estimate - truth) at the TRUE Student-t
    distribution: what the paper's formulas give with the exact F instead of
    the sample. Compared with the simulation in Part F."""
    pdf = lambda x: student_t.pdf(x, nu)
    if name == "VaR":                                          # Corollary 3.12
        q = student_t.ppf(param, nu)
        return np.sqrt(param * (1 - param)) / pdf(q)
    if name == "ES":                                           # eq. (18), ES weight
        q = student_t.ppf(param, nu)
        m = t_true_es(param, nu) - q                           # E[X - q | X > q]
        m2 = quad(lambda x: (x - q) ** 2 * pdf(x), q, np.inf, limit=200)[0] / (1 - param)
        return np.sqrt((m2 - m * m + param * m * m) / (1 - param))
    if name == "Expectile":                                    # Corollary 3.14
        e = t_true_expectile(param, nu)
        F = student_t.cdf(e, nu)
        up = quad(lambda x: (x - e) ** 2 * pdf(x), e, np.inf, limit=200)[0]
        low = nu / (nu - 2) + e * e - up                       # E(X-e)^2 = Var X + e^2
        denom = param * (1 - F) + (1 - param) * F
        return np.sqrt(param ** 2 * up + (1 - param) ** 2 * low) / denom
    # extremile: L-statistic variance (Theorem 3.1) at the true F,
    # 2 * int_{x<y} J(F(x)) J(F(y)) F(x) (1 - F(y)) dx dy, on the grid x = sinh(s)
    from scipy.integrate import cumulative_trapezoid, trapezoid
    r = np.log(0.5) / np.log(param)
    s = np.linspace(-12, 16, 400_001)
    x = np.sinh(s)
    F, S = student_t.cdf(x, nu), student_t.sf(x, nu)
    w = r * F ** (r - 1) * np.cosh(s)                          # J(F(x)) dx/ds
    inner = cumulative_trapezoid(w * F, s, initial=0)
    return np.sqrt(2 * trapezoid(w * S * inner, s))


# ===========================================================================
# PART A - DANIELSSON & ZHOU (2016) TABLE 1
# ===========================================================================
def true_t_var_es(nu, p):
    q = student_t.ppf(p, nu)
    es = student_t.pdf(q, nu) / (1 - p) * (nu + q ** 2) / (nu - 1)
    return q, es


def dz_one(setting):
    n, nu, p = setting
    rng = np.random.default_rng([int(n), int(nu * 10), int(p * 100)])
    q_true, es_true = true_t_var_es(nu, p)
    k = min(max(int(np.ceil(p * (n + 1))), 1), n)            # paper's (n+1) quantile
    v_ratio, e_ratio = [], []
    chunk = max(1, 2_000_000 // n)
    done = 0
    while done < DZ_S:
        m = min(chunk, DZ_S - done)
        xs = np.sort(student_t.rvs(nu, size=(m, n), random_state=rng), axis=1)
        v_ratio.append(xs[:, k - 1] / q_true)
        w = d_ES(positions(n), p)
        e_ratio.append((xs @ w) / w.sum() / es_true)
        done += m
    v, e = np.concatenate(v_ratio), np.concatenate(e_ratio)
    row = dict(n=n, nu=nu, p=p)
    for name, r_ in (("VaR", v), ("ES", e)):
        row[f"{name}_se"] = r_.std()
        row[f"{name}_lo"], row[f"{name}_hi"] = np.percentile(r_, [0.5, 99.5])
    row["more_precise"] = "VaR" if row["VaR_se"] < row["ES_se"] else "ES"
    return row


DZ_PUBLISHED = {  # (n, nu, p): (VaR se, ES se) from their Table 1
    (300, 2.5, 0.99): (0.33, 0.56), (300, 2.5, 0.90): (0.11, 0.20),
    (300, 5.0, 0.99): (0.18, 0.22), (300, 5.0, 0.90): (0.09, 0.10),
    (1000, 2.5, 0.99): (0.15, 0.31), (1000, 2.5, 0.90): (0.06, 0.11),
    (1000, 5.0, 0.99): (0.09, 0.12), (1000, 5.0, 0.90): (0.05, 0.05),
    (12500, 2.5, 0.99): (0.04, 0.09), (12500, 2.5, 0.90): (0.02, 0.03),
    (12500, 5.0, 0.99): (0.02, 0.03), (12500, 5.0, 0.90): (0.01, 0.02),
}


def part_a():
    path = HERE / "sim_dz_table1.csv"
    if path.exists():
        res = pd.read_csv(path)
    else:
        with ProcessPoolExecutor(WORKERS) as ex:
            res = pd.DataFrame(list(ex.map(dz_one, DZ_SETTINGS)))
        res.to_csv(path, index=False)
    banner(f"PART A - DANIELSSON & ZHOU (2016) TABLE 1, S = {DZ_S} per setting")
    print(f"{'n':>6}{'nu':>5}{'p':>6} | {'VaR se':>7}{'(paper)':>8} {'99% interval':>14}"
          f" | {'ES se':>6}{'(paper)':>8} {'99% interval':>14} | more precise")
    for _, r_ in res.iterrows():
        pv, pe = DZ_PUBLISHED[(int(r_.n), r_.nu, r_.p)]
        vi = f"[{r_.VaR_lo:.2f}, {r_.VaR_hi:.2f}]"
        ei = f"[{r_.ES_lo:.2f}, {r_.ES_hi:.2f}]"
        print(f"{int(r_.n):>6}{r_.nu:>5}{r_.p:>6} | {r_.VaR_se:>7.2f}{pv:>8.2f} {vi:>14}"
              f" | {r_.ES_se:>6.2f}{pe:>8.2f} {ei:>14} | {r_.more_precise}")
    print("se = standard deviation of estimate/truth; interval = 0.5% and 99.5% quantiles")


# ===========================================================================
# PART B - MAIN GRID AT MATCHED CAPITAL
# ===========================================================================
def grid_one(setting):
    a, n, lev = setting
    rng = np.random.default_rng([int(a * 10), n, int(lev * 1000)])
    capital = true_es(lev, a)
    params = {m: true_param(m, capital, a) for m in MEASURES_ORDER}
    est = {m: np.empty(R) for m in MEASURES_ORDER}
    se = {m: np.empty(R) for m in MEASURES_ORDER}
    chunk = max(1, 1_000_000 // n)
    for start in range(0, R, chunk):
        m_ = min(chunk, R - start)
        xs_all = np.sort(pareto_q(rng.random((m_, n)), a), axis=1)
        for j, xs in enumerate(xs_all):
            for m in MEASURES_ORDER:
                est[m][start + j], se[m][start + j] = estimate_and_se(m, xs, params[m])
    rows = []
    for m in MEASURES_ORDER:
        e, s = est[m], se[m]
        lo, hi = np.percentile(e, [2.5, 97.5])
        rows.append(dict(alpha=a, n=n, level=lev, capital=capital, measure=m,
                         param=params[m],
                         true_rel_width=(hi - lo) / capital,
                         bias=e.mean() / capital - 1,
                         formula_coverage=np.mean(np.abs(e - capital) <= Z * s),
                         formula_rel_width=np.mean(2 * Z * s) / capital,
                         obs_above=n * (1 - params["VaR"])))
    return rows


def part_b():
    path = HERE / "sim_grid.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    todo = [(a, n, lev) for n in NS for a in ALPHAS for lev in LEVELS
            if done.empty or done[(done.alpha == a) & (done.n == n)
                                  & (done.level == lev)].empty]
    banner(f"PART B - MAIN GRID: {len(todo)} settings to run, R = {R}, {WORKERS} workers")
    if todo:
        with ProcessPoolExecutor(WORKERS) as ex:
            for k, rows in enumerate(ex.map(grid_one, todo), 1):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done.to_csv(path, index=False)          # save after every setting
                a, n, lev = todo[k - 1]
                print(f"  [{k}/{len(todo)}] a = {a}, n = {n}, ES-{lev} done")
    res = done.sort_values(["n", "alpha", "level"])
    for n in NS:
        sub = res[res.n == n]
        print(f"\nn = {n}: TRUE relative width at matched capital "
              "(lowest = most precise; coverage of the formula interval in brackets)")
        tab = sub.assign(cell=[f"{w:.0%} ({c:.0%})" for w, c in
                               zip(sub.true_rel_width, sub.formula_coverage)])
        print(tab.pivot_table(index=["alpha", "level"], columns="measure", values="cell",
                              aggfunc="first")[MEASURES_ORDER].to_string())
    return res


# ===========================================================================
# PART C - BOOTSTRAP COVERAGE ON A SUBSET (slow)
# ===========================================================================
def boot_one(setting):
    a, n, lev = setting
    rng = np.random.default_rng([int(a * 10), n, int(lev * 1000), 7])
    capital = true_es(lev, a)
    params = {m: true_param(m, capital, a) for m in MEASURES_ORDER}
    hits = {m: 0 for m in MEASURES_ORDER}
    widths = {m: [] for m in MEASURES_ORDER}
    for _ in range(BOOT_R):
        x = pareto_q(rng.random(n), a)
        boots = np.sort(x[rng.integers(0, n, (BOOT_B, n))], axis=1)
        for m in MEASURES_ORDER:
            b = np.array([estimate_only(m, s, params[m]) for s in boots])
            lo, hi = np.percentile(b, [2.5, 97.5])
            hits[m] += lo <= capital <= hi
            widths[m].append((hi - lo) / capital)
    return [dict(alpha=a, n=n, level=lev, measure=m, boot_coverage=hits[m] / BOOT_R,
                 boot_rel_width=np.mean(widths[m])) for m in MEASURES_ORDER]


def part_c(grid):
    path = HERE / "sim_bootstrap.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    todo = [s for s in BOOT_SETTINGS if done.empty or done[
        (done.alpha == s[0]) & (done.n == s[1]) & (done.level == s[2])].empty]
    banner(f"PART C - BOOTSTRAP COVERAGE: {len(todo)} settings, "
           f"{BOOT_R} samples x {BOOT_B} resamples")
    if todo:
        with ProcessPoolExecutor(WORKERS) as ex:
            for k, rows in enumerate(ex.map(boot_one, todo), 1):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done.to_csv(path, index=False)
                print(f"  [{k}/{len(todo)}] {todo[k - 1]} done")
    merged = done.merge(grid[["alpha", "n", "level", "measure", "formula_coverage",
                              "true_rel_width"]], on=["alpha", "n", "level", "measure"])
    print(f"\n{'a':>4}{'n':>6}{'level':>7}  {'measure':<10}{'true width':>11}"
          f"{'formula cov.':>14}{'bootstrap cov.':>16}")
    for _, r_ in merged.sort_values(["alpha", "n", "level"]).iterrows():
        print(f"{r_.alpha:>4}{int(r_.n):>6}{r_.level:>7}  {r_.measure:<10}"
              f"{r_.true_rel_width:>11.0%}{r_.formula_coverage:>14.0%}{r_.boot_coverage:>16.0%}")


# ===========================================================================
# PART D - VaR INTERVAL: WHICH DENSITY ESTIMATE MAKES IT WORK?
# ===========================================================================
def kde_silverman(xs, t0):
    n = len(xs)
    iqr = np.subtract(*np.percentile(xs, [75, 25]))
    h = 0.9 * min(xs.std(ddof=1), iqr / 1.34) * n ** (-0.2)
    return np.mean(np.exp(-0.5 * ((t0 - xs) / h) ** 2)) / (h * np.sqrt(2 * np.pi))


def varbw_one(setting):
    a, n, lev = setting
    rng = np.random.default_rng([int(a * 10), n, int(lev * 1000), 11])
    capital = true_es(lev, a)
    p = true_param("VaR", capital, a)
    f_true = a * capital ** (-a - 1)                  # Pareto density at the true VaR
    hits = {"paper rule": 0, "Silverman": 0, "Hall-Sheather": 0, "true f": 0}
    chunk = max(1, 1_000_000 // n)
    for start in range(0, R, chunk):
        m_ = min(chunk, R - start)
        xs_all = np.sort(pareto_q(rng.random((m_, n)), a), axis=1)
        for xs in xs_all:
            v = var_est(xs, p)
            base = np.sqrt(p * (1 - p) / n)
            for key, f in (("paper rule", kde_at(xs, v)), ("Silverman", kde_silverman(xs, v)),
                           ("true f", f_true)):
                hits[key] += abs(v - capital) <= Z * base / f
            hits["Hall-Sheather"] += abs(v - capital) <= Z * var_se_hall_sheather(xs, p)
    return [dict(alpha=a, n=n, level=lev, density=k, coverage=h / R) for k, h in hits.items()]


def part_d():
    path = HERE / "sim_var_bandwidth.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not done.empty and "Hall-Sheather" not in set(done.density):
        done = pd.DataFrame()                 # older file without Hall-Sheather: redo
    todo = [(a, n, lev) for n in VARBW_NS for a in ALPHAS for lev in VARBW_LEVELS
            if done.empty or done[(done.alpha == a) & (done.n == n)
                                  & (done.level == lev)].empty]
    banner(f"PART D - VaR COVERAGE BY DENSITY ESTIMATE: {len(todo)} settings to run")
    if todo:
        with ProcessPoolExecutor(WORKERS) as ex:
            for k, rows in enumerate(ex.map(varbw_one, todo), 1):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done.to_csv(path, index=False)
                print(f"  [{k}/{len(todo)}] {todo[k - 1]} done")
    print_var_bandwidth(done)
    return done


def print_var_bandwidth(res):
    for lev in sorted(res.level.unique()):
        print(f"\nCoverage of the VaR 95% interval at the ES-{lev * 100:g} capital")
        tab = res[res.level == lev].pivot_table(index=["alpha", "n"], columns="density",
                                                values="coverage")
        cols = [c for c in ["paper rule", "Silverman", "Hall-Sheather", "true f"] if c in tab]
        print(tab[cols].map(lambda v: f"{v:.0%}").to_string())


# ===========================================================================
# PART E - RAW ESTIMATES FOR PAPER-STYLE FIGURES
# ===========================================================================
TRUE_SE_BIG = 1_000_000     # large sample standing in for the true distribution


def true_asymptotic_se(name, p, a, n, big):
    """The theorem's asymptotic s.e. at sample size n, evaluated with the TRUE
    distribution (as in the paper's Figures 2 and 5) - no estimation from the sample."""
    k = np.sqrt(len(big) / n)
    if name == "VaR":
        q0 = pareto_q(p, a)
        return np.sqrt(p * (1 - p) / n) / (a * q0 ** (-a - 1))   # exact density
    if name == "ES":
        return se_eM(big, d_ES, p) * k
    if name == "Extremile":
        return se_eM(big, d_extremile, p) * k
    return expectile_se(big, p) * k


def raw_one(setting):
    a, n, lev = setting
    rng = np.random.default_rng([int(a * 10), n, int(lev * 1000), 21])
    capital = true_es(lev, a)
    params = {m: true_param(m, capital, a) for m in MEASURES_ORDER}
    big = np.sort(pareto_q(np.random.default_rng([int(a * 10), 99]).random(TRUE_SE_BIG), a))
    se_true = {m: true_asymptotic_se(m, params[m], a, n, big) for m in MEASURES_ORDER}
    rows = []
    chunk = max(1, 1_000_000 // n)
    for start in range(0, R, chunk):
        m_ = min(chunk, R - start)
        xs_all = np.sort(pareto_q(rng.random((m_, n)), a), axis=1)
        for xs in xs_all:
            for m in MEASURES_ORDER:
                e, se = estimate_and_se(m, xs, params[m])
                se_p = var_se(xs, params[m]) if m == "VaR" else se
                rows.append((a, n, lev, m, e / capital, (e - capital) / se,
                             (e - capital) / se_p, (e - capital) / se_true[m]))
    return rows


def part_e():
    path = HERE / "sim_raw_estimates.csv"
    cols = ["alpha", "n", "level", "measure", "ratio", "z", "z_paper", "z_true"]
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=cols)
    if "z_true" not in done.columns:
        done = pd.DataFrame(columns=cols)     # older file: redo with corrected VaR
    todo = [(a, n, l) for a in PS_ALPHAS for n in PS_NS for l in PS_LEVELS
            if done[(done.alpha == a) & (done.n == n) & (done.level == l)].empty]
    banner(f"PART E - RAW ESTIMATES FOR PAPER-STYLE FIGURES: {len(todo)} settings to run")
    if todo:
        with ProcessPoolExecutor(WORKERS) as ex:
            for k, rows in enumerate(ex.map(raw_one, todo), 1):
                done = pd.concat([done, pd.DataFrame(rows, columns=cols)], ignore_index=True)
                done.to_csv(path, index=False)
                print(f"  [{k}/{len(todo)}] {todo[k - 1]} done")
    done = _numeric_raw(done)
    paper_style_table(done)
    return done


# ===========================================================================
# PART F - STUDENT-t LOSSES: DO THE PARETO RESULTS GENERALISE?
# Same design as Part B, but losses ~ Student-t(nu). Unlike Pareto, the t has a
# body and a left tail, and its tail is only approximately a power law, so this
# checks whether the ranking found for Pareto (and predicted by the asymptotic
# theory) also holds for a distribution like the S&P 500 GARCH residuals.
# ===========================================================================
def student_one(setting):
    nu, n, lev = setting
    rng = np.random.default_rng([int(nu * 10), n, int(lev * 1000), 7])
    capital = t_true_es(lev, nu)
    params = {m: t_true_param(m, capital, nu) for m in MEASURES_ORDER}
    est = {m: np.empty(R) for m in MEASURES_ORDER}
    se = {m: np.empty(R) for m in MEASURES_ORDER}
    chunk = max(1, 1_000_000 // n)
    for start in range(0, R, chunk):
        m_ = min(chunk, R - start)
        xs_all = np.sort(student_t.rvs(nu, size=(m_, n), random_state=rng), axis=1)
        for j, xs in enumerate(xs_all):
            for m in MEASURES_ORDER:
                est[m][start + j], se[m][start + j] = estimate_and_se(m, xs, params[m])
    rows = []
    for m in MEASURES_ORDER:
        e, s = est[m], se[m]
        lo, hi = np.percentile(e, [2.5, 97.5])
        asd = t_asymptotic_sd(m, params[m], nu)
        rows.append(dict(nu=nu, n=n, level=lev, capital=capital, measure=m,
                         param=params[m],
                         true_rel_width=(hi - lo) / capital,
                         theory_rel_width=2 * Z * asd / np.sqrt(n) / capital,
                         bias=e.mean() / capital - 1,
                         formula_coverage=np.mean(np.abs(e - capital) <= Z * s),
                         obs_above=n * student_t.sf(capital, nu)))
    return rows


def pareto_limit_ratios(a):
    """Asymptotic s.d. ratios at matched capital for a Pareto(a) tail, deep in
    the tail (the theorem): ES/VaR and expectile/ES."""
    g = 2 * (a - 1) / (a - 2) * ((a - 1) / a) ** a
    return np.sqrt(g), (a / (a - 1)) ** (a / 2)


def part_f():
    path = HERE / "sim_student.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    todo = [(nu, n, lev) for n in STUDENT_NS for nu in STUDENT_NUS for lev in STUDENT_LEVELS
            if done.empty or done[(done.nu == nu) & (done.n == n) & (done.level == lev)].empty]
    banner(f"PART F - STUDENT-t: {len(todo)} settings to run, R = {R}, {WORKERS} workers")
    if todo:
        with ProcessPoolExecutor(WORKERS) as ex:
            for k, rows in enumerate(ex.map(student_one, todo), 1):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done.to_csv(path, index=False)
                print(f"  [{k}/{len(todo)}] nu = {todo[k - 1][0]:g}, n = {todo[k - 1][1]}, "
                      f"ES-{todo[k - 1][2] * 100:g} done")
    student_tables(done)
    return done


def student_tables(res):
    """Printed summary + two LaTeX tables in the VU template style."""
    res = res.copy()
    res["measure"] = pd.Categorical(res.measure, MEASURES_ORDER, ordered=True)
    banner("PART F - true relative width at matched capital, Student-t "
           "(theory = asymptotic formula at the true distribution)")
    for (nu, n), s in res.groupby(["nu", "n"]):
        w = s.pivot(index="level", columns="measure", values="true_rel_width")
        th = s.pivot(index="level", columns="measure", values="theory_rel_width")
        print(f"\nnu = {nu:g}, n = {int(n)}:   simulated (theory)")
        for lev in w.index:
            cells = "  ".join(f"{m[:4]} {w.loc[lev, m]:5.1%} ({th.loc[lev, m]:5.1%})"
                              for m in MEASURES_ORDER)
            print(f"  ES-{lev * 100:<5g} {cells}")

    def table(lines, caption, label, header, colspec):
        out = [r"\begin{table}[H]", r"    \centering", f"    \\caption{{{caption}}}",
               f"    \\begin{{tabular}}{{{colspec}}}", r"        \hline",
               "        " + header + r" \\", r"        \hline"]
        out += ["        " + l + r" \\" + "\n        \\hline" for l in lines]
        out += [r"    \end{tabular}", f"    \\label{{{label}}}", r"\end{table}"]
        return "\n".join(out) + "\n"

    # table 1: true widths, best measure in bold
    lines = []
    for nu in sorted(res.nu.unique(), reverse=True):
        for n in [n for n in sorted(res.n.unique()) if n >= 1000]:
            for lev in [l for l in (0.90, 0.975, 0.99) if l in set(res.level)]:
                s = res[(res.nu == nu) & (res.n == n) & (res.level == lev)].set_index("measure")
                w = [s.loc[m, "true_rel_width"] for m in MEASURES_ORDER]
                best = int(np.argmin(w))
                cells = [(rf"\textbf{{{v:.1%}}}" if i == best else f"{v:.1%}").replace("%", r"\%")
                         for i, v in enumerate(w)]
                lines.append(f"{nu:g} & {n} & ES-{lev * 100:g} & " + " & ".join(cells))
    (HERE / "sim_student_widths.tex").write_text(table(
        lines, "True relative width of the 95\\% interval at equal capital, Student-$t$ "
               "losses; the most precise measure in bold",
        "tab:sim-student", r"$\nu$ & $n$ & Capital & VaR & ES & Extremile & Expectile",
        "|c|c|c|c|c|c|c|"))

    # table 2: ratios - simulation vs asymptotic formula vs Pareto theorem
    lines, rows = [], []
    n_max = int(res.n.max())
    for nu in sorted(res.nu.unique()):
        lim_es, lim_ex = pareto_limit_ratios(nu)
        for lev in [l for l in (0.90, 0.975, 0.99) if l in set(res.level)]:
            s = res[(res.nu == nu) & (res.n == n_max) & (res.level == lev)].set_index("measure")
            r_sim = (s.loc["ES", "true_rel_width"] / s.loc["VaR", "true_rel_width"],
                     s.loc["Expectile", "true_rel_width"] / s.loc["ES", "true_rel_width"])
            r_th = (s.loc["ES", "theory_rel_width"] / s.loc["VaR", "theory_rel_width"],
                    s.loc["Expectile", "theory_rel_width"] / s.loc["ES", "theory_rel_width"])
            rows.append((nu, lev, *r_sim, *r_th, lim_es, lim_ex))
            lines.append(f"{nu:g} & ES-{lev * 100:g} & {r_sim[0]:.2f} & {r_th[0]:.2f} & "
                         f"{lim_es:.2f} & {r_sim[1]:.2f} & {r_th[1]:.2f} & {lim_ex:.2f}")
    (HERE / "sim_student_ratios.tex").write_text(table(
        lines, f"Width ratios at equal capital, Student-$t$, $n={n_max}$: simulation, "
               "asymptotic formula at the true distribution, and the Pareto limit with "
               "$a=\\nu$ (ES/VaR $<1$: ES more precise)",
        "tab:sim-student-ratio",
        r"$\nu$ & Capital & \multicolumn{3}{c|}{ES / VaR} & \multicolumn{3}{c|}{Expectile / ES}"
        r" \\ \cline{3-8}" "\n        " r" & & sim. & formula & Pareto & sim. & formula & Pareto",
        "|c|c|c|c|c|c|c|c|"))
    print(f"\nwidth ratios, n = {n_max}: simulated / asymptotic formula / Pareto limit (a = nu)")
    for nu, lev, s1, s2, t1, t2, l1, l2 in rows:
        print(f"  nu = {nu:g}, ES-{lev * 100:g}:  ES/VaR {s1:.2f} / {t1:.2f} / {l1:.2f}   "
              f"Expectile/ES {s2:.2f} / {t2:.2f} / {l2:.2f}")
    print("saved sim_student_widths.tex and sim_student_ratios.tex")


def _numeric_raw(raw):
    raw = raw.copy()
    for c in ("alpha", "n", "level", "ratio", "z", "z_paper", "z_true"):
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    raw["n"] = raw["n"].astype(int)
    return raw


def paper_style_table(raw):
    """Bias, standard deviation and RMSE of estimate/truth (in % of the true
    capital), and coverage of the formula interval - like the paper's Table S1."""
    g = raw.groupby(["alpha", "n", "level", "measure"])
    tab = pd.DataFrame({"bias": g.ratio.mean() - 1,
                        "sd": g.ratio.std(),
                        "rmse": g.ratio.apply(lambda r: np.sqrt(np.mean((r - 1) ** 2))),
                        "coverage": g.z.apply(lambda z: np.mean(np.abs(z) <= Z)),
                        "coverage_paper_rule": g.z_paper.apply(
                            lambda z: np.mean(np.abs(z) <= Z)),
                        # shape of the sampling distribution (true s.e.):
                        "below_truth": g.ratio.apply(lambda r: np.mean(r < 1)),
                        "miss_low": g.z_true.apply(lambda z: np.mean(z < -Z)),
                        "miss_high": g.z_true.apply(lambda z: np.mean(z > Z)),
                        }).reset_index()
    tab["measure"] = pd.Categorical(tab.measure, MEASURES_ORDER, ordered=True)
    tab = tab.sort_values(["level", "alpha", "n", "measure"])
    tab.to_csv(HERE / "sim_table_bias_sd_rmse.csv", index=False)
    lines = [r"\begin{tabular}{rrlrrrr}", r"\hline",
             r"$a$ & $n$ & measure & bias & s.d. & RMSE & coverage \\", r"\hline"]
    for lev in PS_LEVELS:
        lines.append(rf"\multicolumn{{7}}{{l}}{{capital = true ES-{lev * 100:g}}} \\")
        for _, r_ in tab[tab.level == lev].iterrows():
            lines.append(f"{r_.alpha:g} & {int(r_.n)} & {r_.measure} & {r_.bias:+.1%} & "
                         f"{r_.sd:.1%} & {r_.rmse:.1%} & {r_.coverage:.0%} \\\\"
                         .replace("%", r"\%"))
    lines += [r"\hline", r"\end{tabular}"]
    (HERE / "sim_table_bias_sd_rmse.tex").write_text("\n".join(lines) + "\n")
    for lev in PS_LEVELS:
        print(f"\nEstimate / truth, capital = true ES-{lev * 100:g} "
              "(bias, s.d. and RMSE in % of the true capital)")
        sub = tab[tab.level == lev]
        print(sub.drop(columns="level").to_string(index=False, formatters={
            "bias": "{:+.1%}".format, "sd": "{:.1%}".format, "rmse": "{:.1%}".format,
            "coverage": "{:.0%}".format, "coverage_paper_rule": "{:.0%}".format,
            "below_truth": "{:.0%}".format, "miss_low": "{:.1%}".format,
            "miss_high": "{:.1%}".format}))
    print("coverage: 95% interval from the sample (VaR: Hall-Sheather s.e.); "
          "coverage_paper_rule: VaR with the paper's density rule")
    print("below_truth: share of estimates below the true capital (50% if symmetric); "
          "miss_low / miss_high: share of true-s.e. intervals lying above / below the truth "
          "(2.5% each if normal)")


# ===========================================================================
# FIGURES (Vilnius University colours)
# ===========================================================================
VU_BURGUNDY, VU_PINK = "#78003F", "#E64164"
VU_DARK_GREY, VU_LIGHT_GREY, VU_MID_GREY = "#414141", "#DCDCDC", "#8C8C8C"
LOOK = {"VaR": dict(color=VU_MID_GREY, marker="D"),
        "ES": dict(color=VU_BURGUNDY, marker="o"),
        "Extremile": dict(color=VU_PINK, marker="s"),
        "Expectile": dict(color=VU_DARK_GREY, marker="v")}
SHOW_TITLES = True


def banner(text, width=78):
    print("\n" + "=" * width + f"\n{text}\n" + "=" * width)


def vu_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 11, "text.color": VU_DARK_GREY,
        "axes.labelcolor": VU_DARK_GREY, "axes.edgecolor": VU_DARK_GREY,
        "xtick.color": VU_DARK_GREY, "ytick.color": VU_DARK_GREY,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": VU_LIGHT_GREY, "lines.linewidth": 2.2, "lines.markersize": 6,
        "legend.frameon": False, "savefig.bbox": "tight"})


def save(fig, name, lithuanian=True):
    """Save the figure as name.pdf/.png. lithuanian=True: also a translated copy
    graphs_lt/name_lt.pdf/.png (lt_figures.py). The thesis figures drawn
    directly in Lithuanian (see save_lt) pass lithuanian=False."""
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=300)
    print(f"saved {HERE / name}.pdf and .png")
    if MAKE_LITHUANIAN and lithuanian and save_lithuanian is not None:
        save_lithuanian(fig, HERE / name)


# ---------------------------------------------------------------------------
# THESIS-SIZE FIGURES (Figure 2 and the two winner maps in the appendix)
# The supervisor asked for larger, easier-to-read versions of these figures.
# They are drawn 16 cm wide (= the text width of the thesis template) with
# 9 pt text, once in English and once directly in Lithuanian (no translation
# step), and the Lithuanian copy is saved as graphs_lt/name_lt.pdf/.png.
# In LaTeX include them with width=\textwidth.
# ---------------------------------------------------------------------------
PAGE_WIDTH = 6.3                    # inches = 16 cm
PAGE_RC = {"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
           "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
           "lines.linewidth": 1.6, "lines.markersize": 4.5, "axes.linewidth": 0.6,
           "grid.linewidth": 0.5, "hatch.linewidth": 0.6, "savefig.bbox": None,
           "mathtext.fontset": "custom", "mathtext.rm": "sans",
           "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
           "mathtext.cal": "sans", "mathtext.sf": "sans", "pdf.fonttype": 42}


def num(value, digits, lang):
    """Number with a decimal point (en) or a decimal comma (lt)."""
    s = f"{value:.{digits}f}"
    return s.replace(".", ",") if lang == "lt" else s


def short_num(value, lang):
    """2.5 -> '2.5' / '2,5', 4.0 -> '4'."""
    return num(value, 1, lang).rstrip("0").rstrip(",.")


def es_label(level, lang):
    """Capital level as ES with a subscript: ES_{0.90}, ES_{0,975}."""
    s = f"{level:.3f}"
    s = s[:-1] if s.endswith("0") else s
    return "$\\mathrm{ES}_{" + (s.replace(".", "{,}") if lang == "lt" else s) + "}$"


def big_int(n, lang):
    """5000 stays 5000; from 10 000 a thin space (lt) or comma (en) is used."""
    if n < 10_000:
        return str(int(n))
    return f"{int(n):,}".replace(",", " " if lang == "lt" else ",")


def save_lt(fig, name):
    """Save a figure drawn directly in Lithuanian as graphs_lt/name_lt.pdf/.png,
    in MASTER/graphs_lt if that folder exists, otherwise next to this script."""
    folder = HERE.parent / "graphs_lt"
    if not folder.is_dir():
        folder = HERE / "graphs_lt"
    folder.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}_lt.{ext}", dpi=300)
    print(f"saved {folder / name}_lt.pdf and .png")


def paper_rule_limit(a, lev, share=0.10):
    """Theorem 4.1 of the thesis for Pareto(a), capital = true ES at `lev`:
    limit of the coverage of the VaR 95% interval with the paper's density
    rule (window holding >= `share` of the data). Same formula as in
    var_coverage_limit.py."""
    from scipy.stats import norm
    capital = true_es(lev, a)                              # = true VaR_p
    p = true_param("VaR", capital, a)
    cdf = lambda x: 0.0 if x < 1 else 1 - x ** (-a)
    h0 = brentq(lambda h: cdf(capital + h) - cdf(capital - h) - share, 1e-9, 1e4)
    f_q = a * capital ** (-a - 1)                          # true density at the VaR
    f_bar = quad(lambda x: norm.pdf((capital - x) / h0) / h0 * a * x ** (-a - 1),
                 1, np.inf, limit=400)[0]                  # smoothed density
    return 2 * norm.cdf(Z * f_q / f_bar) - 1


def _beyond(df):
    return np.array([expected_obs_above(a, n, l) < MIN_EXPECTED_OBS
                     for a, n, l in zip(df.alpha, df.n, df.level)])


def _plot_split(ax, x, y, beyond, look, label=None):
    """Solid line + filled markers where supported by data, dotted line +
    hollow markers where fewer than MIN_EXPECTED_OBS observations lie above."""
    x, y, beyond = np.asarray(x), np.asarray(y), np.asarray(beyond)
    ok = ~beyond
    ax.plot(x, y, color=look["color"], lw=1.3, ls=":", zorder=1)
    ax.plot(np.where(ok, x, np.nan), np.where(ok, y, np.nan), color=look["color"],
            lw=2.4, zorder=2)
    ax.plot(x[ok], y[ok], ls="none", marker=look["marker"], color=look["color"],
            zorder=3, label=label)
    ax.plot(x[~ok], y[~ok], ls="none", marker=look["marker"], mfc="white",
            mec=look["color"], mew=1.5, zorder=3)


def figure_price(res, n):
    sub = res[res.n == n]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True)
    axes = axes.ravel()
    alphas = sorted(sub.alpha.unique(), reverse=True)
    for ax in axes[len(alphas):-1]:
        ax.axis("off")                        # unused panels (only in a quick test)
    for ax, a in zip(axes, alphas):
        s = sub[sub.alpha == a]
        levs = sorted(s.level.unique())
        for m in MEASURES_ORDER:
            sm = s[s.measure == m].sort_values("level")
            _plot_split(ax, range(len(sm)), sm.true_rel_width, _beyond(sm), LOOK[m], m)
        ax.set_title(f"Tail index a = {a:g}" + ("  (variance infinite)" if a <= 2 else ""),
                     loc="left", fontweight="bold")
        ax.set_xticks(range(len(levs)))
        ax.set_xticklabels([f"ES-{l * 100:g}" for l in levs])
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.set_xlabel("Capital level (true ES at this level)")
        ax.set_ylabel("True relative width (95%)")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax = axes[-1]
    ax.axis("off")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=LOOK[m]["color"], marker=LOOK[m]["marker"], lw=2.4)
               for m in MEASURES_ORDER]
    handles.append(Line2D([], [], color=VU_DARK_GREY, ls=":", marker="o", mfc="white",
                          mec=VU_DARK_GREY))
    labels = MEASURES_ORDER + [f"< {MIN_EXPECTED_OBS} observations expected above the capital"]
    ax.legend(handles, labels, loc="upper left", fontsize=9.5, frameon=False)
    ax.text(0.02, 0.58,
            "How to read this figure\n\n"
            "Losses are simulated from a Pareto distribution\n"
            "with tail index a (smaller a = heavier tail).\n\n"
            "At each capital level, all four measures are set\n"
            "to the level that gives exactly the TRUE capital.\n\n"
            f"Vertical axis: spread of the R = {R} estimates\n"
            "around the truth (2.5%-97.5%), relative to the\n"
            "capital. Lower = the measure pins down the capital\n"
            "more precisely. No formula is involved.\n\n"
            "Hollow markers: the sample barely reaches this\n"
            "capital, so every estimate is mostly extrapolation.",
            transform=ax.transAxes, va="top", fontsize=9.5, linespacing=1.35)
    if SHOW_TITLES:
        fig.suptitle(f"True statistical price at matched capital, n = {n}",
                     color=VU_BURGUNDY, fontweight="bold")
    fig.tight_layout()
    save(fig, f"sim_price_n{n}")


def figure_winner_map(res, key="alpha", sym="a", fname="sim_winner_map", lang="en"):
    """Most precise measure per tail index (rows), capital level (columns) and
    sample size (one panel per n, stacked). key/sym: 'alpha'/'a' for Pareto,
    'nu'/'nu' for Student-t. Each cell: the most precise measure and the true
    relative widths of the best and the second best. Grey cell with '≈': the
    two best differ by less than TIE_REL (simulation noise). Hatched cell:
    fewer than MIN_EXPECTED_OBS observations expected above the capital."""
    T = {"en": dict(short={"VaR": "VaR", "ES": "ES", "Extremile": "Extr.", "Expectile": "Expt."},
                    long={"VaR": "VaR", "ES": "ES", "Extremile": "Extremile",
                          "Expectile": "Expectile"},
                    xlabel="Capital $C$ (true ES at this level)",
                    tie=f"difference < {TIE_REL:.0%} (≈)",
                    beyond=f"< {MIN_EXPECTED_OBS} observations expected above $C$"),
         "lt": dict(short={"VaR": "VaR", "ES": "ES", "Extremile": "Ekstr.", "Expectile": "Eksp."},
                    long={"VaR": "VaR", "ES": "ES", "Extremile": "Ekstremilis",
                          "Expectile": "Ekspektilis"},
                    xlabel="Kapitalas $C$ (tikrasis ES šiame lygmenyje)",
                    tie=f"skirtumas < {TIE_REL:.0%} (≈)",
                    beyond=f"< {MIN_EXPECTED_OBS} tikėtinų stebėjimų virš $C$")}[lang]
    sym_tex = "$\\nu$" if key == "nu" else "$a$"
    fill = {m: LOOK[m]["color"] for m in MEASURES_ORDER}
    tie_fill = "#EDEDED"
    ns = sorted(res.n.unique())
    tails = sorted(res[key].unique(), reverse=True)          # lighter tail on top
    levs = sorted(res.level.unique())
    with mpl.rc_context(PAGE_RC):
        fig, axes = plt.subplots(len(ns), 1, layout="constrained", figsize=(
            PAGE_WIDTH, len(ns) * (0.36 * len(tails) + 0.55) + 0.55))
        axes = np.atleast_1d(axes)
        for ax, n in zip(axes, ns):
            sub = res[res.n == n]
            for i, a in enumerate(tails):
                for j, l in enumerate(levs):
                    cell = sub[(sub[key] == a) & (sub.level == l)].sort_values("true_rel_width")
                    best, runner = cell.iloc[0], cell.iloc[1]
                    tie = (runner.true_rel_width - best.true_rel_width) / best.true_rel_width < TIE_REL
                    exp_obs = (expected_obs_above(a, n, l) if key == "alpha"
                               else cell.obs_above.iloc[0])
                    beyond = exp_obs < MIN_EXPECTED_OBS
                    face = tie_fill if tie else fill[best.measure]
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=face,
                                 edgecolor="white", lw=1.5, hatch="////" if beyond else None,
                                 zorder=1))
                    ink = VU_DARK_GREY if tie else "white"
                    name = (f"{T['short'][best.measure]} ≈ {T['short'][runner.measure]}" if tie
                            else T["short"][best.measure])
                    box = dict(boxstyle="round,pad=0.25", fc=face, ec="none") if beyond else None
                    ax.text(j, i - 0.13, name, ha="center", va="center", color=ink,
                            fontweight="bold", fontsize=8, bbox=box, zorder=2)
                    ax.text(j, i + 0.22, f"{num(100 * best.true_rel_width, 1, lang)}% / "
                            f"{num(100 * runner.true_rel_width, 1, lang)}%", ha="center",
                            va="center", color=ink, fontsize=6.5, bbox=box, zorder=2)
            ax.set_xlim(-0.5, len(levs) - 0.5)
            ax.set_ylim(len(tails) - 0.5, -0.5)
            ax.set_xticks(range(len(levs)))
            ax.set_xticklabels([es_label(l, lang) for l in levs])
            ax.set_yticks(range(len(tails)))
            ax.set_yticklabels([f"{sym_tex} = {short_num(a, lang)}" for a in tails])
            ax.tick_params(length=0)
            ax.grid(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
            ax.set_title(f"$n$ = {big_int(n, lang)}", loc="left", fontweight="bold",
                         color=VU_BURGUNDY, pad=4)
        axes[-1].set_xlabel(T["xlabel"])
        shown = [m for m in MEASURES_ORDER[:3]]
        handles = [mpl.patches.Patch(facecolor=fill[m], edgecolor="none") for m in shown]
        handles += [mpl.patches.Patch(facecolor=tie_fill, edgecolor="none"),
                    mpl.patches.Patch(facecolor="white", edgecolor=VU_MID_GREY, hatch="////",
                                      lw=0.6)]
        fig.legend(handles, [T["long"][m] for m in shown] + [T["tie"], T["beyond"]],
                   loc="outside lower center", ncol=5, handlelength=1.6, columnspacing=1.0,
                   fontsize=7.5, frameon=False)
        if lang == "lt":
            save_lt(fig, fname)
        else:
            save(fig, fname, lithuanian=False)
        plt.close(fig)


def figure_coverage(res, lev=0.90, vb=None):
    ns = sorted(res.n.unique())
    fig, axes = plt.subplots(1, len(ns), figsize=(4.4 * len(ns), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, ns):
        s = res[(res.n == n) & (res.level == lev)]
        for m in MEASURES_ORDER:
            sm = s[s.measure == m].sort_values("alpha", ascending=False)
            if m == "VaR" and vb is not None and "Hall-Sheather" in set(vb.density):
                for dens, look in (("Hall-Sheather", LOOK["VaR"]),
                                   ("paper rule", dict(color=VU_LIGHT_GREY, marker="D"))):
                    v = vb[(vb.n == n) & (vb.level == lev) & (vb.density == dens)] \
                        .sort_values("alpha", ascending=False)
                    _plot_split(ax, v.alpha, v.coverage, _beyond(v), look)
                continue
            _plot_split(ax, sm.alpha, sm.formula_coverage, _beyond(sm), LOOK[m], m)
        ax.axhline(0.95, color=VU_DARK_GREY, lw=1, ls="--")
        ax.text(s.alpha.max(), 0.96, "nominal 95%", fontsize=8.5, ha="left", va="bottom")
        ax.invert_xaxis()
        ax.set_ylim(0, 1.02)
        ax.set_title(f"n = {n}", loc="left", fontweight="bold")
        ax.set_xlabel("Tail index a  (heavier tail →)")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.tick_params(labelleft=True)
    axes[0].set_ylabel(f"Coverage of the paper's 95% interval\n(capital = true ES-{lev * 100:g})")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=LOOK[m]["color"], marker=LOOK[m]["marker"], lw=2.4)
               for m in MEASURES_ORDER]
    labels = list(MEASURES_ORDER)
    if vb is not None and "Hall-Sheather" in set(vb.density):
        labels[0] = "VaR (Hall–Sheather)"
        handles.append(Line2D([], [], color=VU_LIGHT_GREY, marker="D", lw=2.4))
        labels.append("VaR (paper's density rule)")
    handles.append(Line2D([], [], color=VU_DARK_GREY, ls=":", marker="o", mfc="white"))
    labels.append(f"< {MIN_EXPECTED_OBS} obs. expected above capital")
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    if SHOW_TITLES:
        fig.suptitle("Do the framework's asymptotic intervals hold? (share containing the truth)",
                     color=VU_BURGUNDY, fontweight="bold")
    fig.tight_layout()
    save(fig, "sim_coverage")


def figure_var_coverage(vb, lang="en"):
    """Figure 2 of the thesis. Coverage of the VaR 95% interval with the paper's
    density rule (left) and with the Hall-Sheather estimate (right), for the
    capital = true ES at each level in VARBW_LEVELS (one row per level).
    One line per tail index a (darker = heavier tail). Dotted lines on the
    left: the limit of Theorem 4.1 (paper_rule_limit), which the simulated
    coverage should approach as n grows."""
    T = {"en": dict(paper="Paper's density rule", hs="Hall–Sheather estimate",
                    ylabel="Coverage of the VaR 95% interval", xlabel="Sample size $n$",
                    nominal="nominal level 95%", limit="limit of Theorem 4.1"),
         "lt": dict(paper="Straipsnio tankio taisyklė", hs="Hall–Sheather įvertis",
                    ylabel="VaR 95% PI padengimas", xlabel="Imties dydis $n$",
                    nominal="nominalus lygmuo 95%", limit="4.1 teoremos riba")}[lang]
    alphas = sorted(vb.alpha.unique(), reverse=True)              # 4, 3, 2.5, 2.2, 2
    shades = dict(zip(alphas, ["#E8A9C4", "#D06A96", "#A8326A", "#78003F", "#3E0021"]))
    marks = dict(zip(alphas, ["o", "s", "D", "^", "v"]))
    levels = sorted(vb.level.unique())
    ns = sorted(vb.n.unique())
    pct = lambda v, _: num(100 * v, 0, lang) + "%"
    with mpl.rc_context(PAGE_RC):
        fig, axes = plt.subplots(len(levels), 2, figsize=(PAGE_WIDTH, 0.4 + 2.25 * len(levels)),
                                 sharex=True, sharey=True, squeeze=False, layout="constrained")
        for i, lev in enumerate(levels):
            for j, (dens, title) in enumerate((("paper rule", T["paper"]),
                                               ("Hall-Sheather", T["hs"]))):
                ax = axes[i, j]
                for a in alphas:
                    s_ = vb[(vb.alpha == a) & (vb.level == lev) & (vb.density == dens)] \
                        .sort_values("n")
                    ax.plot(s_.n, s_.coverage, color=shades[a], marker=marks[a], zorder=3)
                    if j == 0:
                        ax.hlines(paper_rule_limit(a, lev), ns[0], ns[-1], color=shades[a],
                                  lw=1.0, ls=(0, (1, 1.5)), zorder=2)
                ax.axhline(0.95, color=VU_DARK_GREY, lw=0.8, ls="--", zorder=1)
                if j == 0:
                    ax.text(ns[0], 0.965, T["nominal"], fontsize=7.5, va="bottom")
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(mpl.ticker.FixedLocator(ns))
                ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
                ax.set_xticklabels([big_int(v, lang) for v in ns])
                ax.set_xlim(ns[0] / 1.4, ns[-1] * 1.4)
                ax.set_ylim(0, 1.05)
                ax.yaxis.set_major_formatter(pct)
                ax.set_title(f"{title}, $C$ = {es_label(lev, lang)}", loc="left",
                             fontweight="bold", color=VU_BURGUNDY, pad=4)
                if i == len(levels) - 1:
                    ax.set_xlabel(T["xlabel"])
                if j == 0:
                    ax.set_ylabel(T["ylabel"])
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=shades[a], marker=marks[a], lw=1.6) for a in alphas]
        labels = [f"$a$ = {short_num(a, lang)}" for a in alphas]
        handles.append(Line2D([], [], color=VU_DARK_GREY, lw=1.0, ls=(0, (1, 1.5))))
        labels.append(T["limit"])
        fig.legend(handles, labels, loc="outside lower center", ncol=6, handlelength=2.2,
                   columnspacing=1.2, frameon=False)
        if lang == "lt":
            save_lt(fig, "sim_var_coverage")
        else:
            save(fig, "sim_var_coverage", lithuanian=False)
        plt.close(fig)


# ===========================================================================
# RUN
# ===========================================================================
def figure_boxplots(raw, lev=None):
    lev = PS_LEVELS[0] if lev is None else lev
    sub = raw[raw.level == lev]
    alphas, ns = sorted(sub.alpha.unique(), reverse=True), sorted(sub.n.unique())
    fig, axes = plt.subplots(len(alphas), len(ns), figsize=(3.6 * len(ns), 3.6 * len(alphas)),
                             squeeze=False)
    for i, a in enumerate(alphas):
        for j, n in enumerate(ns):
            ax = axes[i, j]
            data = [sub[(sub.alpha == a) & (sub.n == n) & (sub.measure == m)].ratio
                    for m in MEASURES_ORDER]
            bp = ax.boxplot(data, whis=(2.5, 97.5), showfliers=False, patch_artist=True,
                            widths=0.6, medianprops=dict(color="white", lw=2))
            for box, m in zip(bp["boxes"], MEASURES_ORDER):
                box.set(facecolor=LOOK[m]["color"], edgecolor=LOOK[m]["color"])
            for k, m in enumerate(MEASURES_ORDER):
                for part in ("whiskers", "caps"):
                    for line in bp[part][2 * k:2 * k + 2]:
                        line.set(color=LOOK[m]["color"], lw=1.5)
            ax.axhline(1, color=VU_DARK_GREY, lw=1, ls="--")
            ax.set_xticks(range(1, len(MEASURES_ORDER) + 1))
            ax.set_xticklabels(MEASURES_ORDER, fontsize=9)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"a = {a:g}, n = {n}", loc="left", fontweight="bold", fontsize=10)
            if j == 0:
                ax.set_ylabel("Estimate / true capital")
        # same scale within a row, so the effect of n is visible
        lo = min(ax.get_ylim()[0] for ax in axes[i]); hi = max(ax.get_ylim()[1] for ax in axes[i])
        for ax in axes[i]:
            ax.set_ylim(lo, hi)
    fig.text(0.5, -0.03, f"Each box: {R} estimates of the same true capital (true ES-{lev * 100:g}), "
             "divided by the truth; dashed line = perfect estimate.\nBox = middle 50% of "
             "estimates, whiskers = middle 95%. Shorter whiskers = more precise. "
             "All four measures target the same capital.", ha="center", fontsize=9,
             linespacing=1.4)
    if SHOW_TITLES:
        fig.suptitle("How far off are the estimates? (paper-style boxplots)",
                     color=VU_BURGUNDY, fontweight="bold")
    fig.tight_layout()
    save(fig, "sim_boxplots")


def figure_densities(raw, lev=None, kind="true"):
    """kind = "true":    error / TRUE asymptotic s.e.  -> does the theorem hold?
                         (the paper's Figures 2 and 5)
       kind = "plugin":  error / s.e. estimated from the sample -> does the
                         interval computed from one sample work?"""
    from scipy.stats import gaussian_kde, norm
    lev = PS_LEVELS[0] if lev is None else lev
    sub = raw[raw.level == lev]
    alphas, ns = sorted(sub.alpha.unique(), reverse=True), sorted(sub.n.unique())
    shades = dict(zip(ns, [VU_LIGHT_GREY, "#B0607F", VU_BURGUNDY][-len(ns):]))
    if len(ns) == 3:
        shades = {ns[0]: "#C7A0B4", ns[1]: "#B0607F", ns[2]: VU_BURGUNDY}
    grid = np.linspace(-6, 6, 400)
    fig, axes = plt.subplots(len(alphas), len(MEASURES_ORDER),
                             figsize=(3.2 * len(MEASURES_ORDER), 3.2 * len(alphas)),
                             sharex=True, sharey=True, squeeze=False)
    for i, a in enumerate(alphas):
        for j, m in enumerate(MEASURES_ORDER):
            ax = axes[i, j]
            ax.axvspan(-Z, Z, color=VU_LIGHT_GREY, alpha=0.35, lw=0)
            ax.plot(grid, norm.pdf(grid), color=VU_DARK_GREY, lw=1.5, ls="--")
            cov_lines = ["coverage"]
            col = "z_true" if kind == "true" else "z"
            for n in ns:
                z = sub[(sub.alpha == a) & (sub.n == n) & (sub.measure == m)][col].to_numpy()
                z = z[np.isfinite(z)]
                cov_lines.append(f"n = {n}: {np.mean(np.abs(z) <= Z):.0%}")
                ax.plot(grid, gaussian_kde(np.clip(z, -8, 8), bw_method=0.25)(grid),
                        color=shades[n], lw=2)
            # coverage as text in the empty upper-right corner
            ax.text(0.98, 0.97, "\n".join(cov_lines), transform=ax.transAxes, ha="right",
                    va="top", fontsize=8, color=VU_DARK_GREY, linespacing=1.3)
            label = ("VaR (Hall–Sheather)" if m == "VaR" and kind == "plugin"
                     and VAR_SE_METHOD == "hall_sheather" else m)
            ax.set_title(f"{label}, a = {a:g}", loc="left", fontweight="bold", fontsize=10)
            ax.tick_params(labelbottom=True, labelleft=True)
            if i == len(alphas) - 1:
                ax.set_xlabel("(estimate − truth) / true asymptotic s.e." if kind == "true"
                              else "(estimate − truth) / estimated s.e.")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=VU_DARK_GREY, ls="--", lw=1.5)] + \
              [Line2D([], [], color=shades[n], lw=2.2) for n in ns]
    ideal = "ideal N(0,1): theorem holds" if kind == "true" else "ideal N(0,1): intervals correct"
    fig.legend(handles, [ideal] + [f"n = {n}" for n in ns],
               loc="lower center", ncol=len(ns) + 1, frameon=False, bbox_to_anchor=(0.5, -0.07))
    axes[0, 0].set_ylim(0, 0.62)
    if kind == "true":
        note = ("Errors divided by the TRUE asymptotic standard error of the theorem (as in "
                "Figures 2 and 5 of Debrauwer et al.).\nIf the asymptotic theory holds at this "
                "sample size, the curves match the dashed bell; share inside the grey band (top "
                "right) should be 95%.")
        title = "Is the estimator asymptotically normal? (paper-style, true standard error)"
        fname = "sim_densities"
    else:
        note = ("Errors divided by the standard error ESTIMATED from each sample, i.e. what a "
                "practitioner computes.\nCurves matching the bell = the 95% intervals work; "
                "flatter = too narrow, taller = too wide (conservative).")
        title = "Does the interval computed from one sample work? (estimated standard error)"
        fname = "sim_densities_plugin"
    fig.text(0.5, -0.13, note, ha="center", fontsize=9, linespacing=1.4)
    if SHOW_TITLES:
        fig.suptitle(f"{title}, capital = true ES-{lev * 100:g}",
                     color=VU_BURGUNDY, fontweight="bold")
    fig.tight_layout()
    save(fig, fname)


def figure_student_price(st):
    """Part F: true statistical price for Student-t, one row per n, one column per nu.
    Markers = simulation, thin dashed line = asymptotic formula at the true F."""
    nus = sorted(st.nu.unique(), reverse=True)
    ns = sorted(st.n.unique())
    fig, axes = plt.subplots(len(ns), len(nus), figsize=(4.2 * len(nus), 3.4 * len(ns) + 0.8),
                             sharey="row", squeeze=False)
    for i, n in enumerate(ns):
        for j, nu in enumerate(nus):
            ax = axes[i, j]
            s = st[(st.n == n) & (st.nu == nu)]
            levs = sorted(s.level.unique())
            for m in MEASURES_ORDER:
                sm = s[s.measure == m].sort_values("level")
                x = range(len(sm))
                ax.plot(x, sm.theory_rel_width, color=LOOK[m]["color"], lw=1.0, ls="--",
                        zorder=1)
                _plot_split(ax, x, sm.true_rel_width,
                            (sm.obs_above < MIN_EXPECTED_OBS).to_numpy(), LOOK[m])
            ax.set_title(f"$\\nu$ = {nu:g}, n = {n}", loc="left", fontweight="bold")
            ax.set_xticks(range(len(levs)))
            ax.set_xticklabels([f"ES-{l * 100:g}" for l in levs], fontsize=8.5)
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
            ax.tick_params(labelleft=True)
            if i == len(ns) - 1:
                ax.set_xlabel("Capital level (true ES at this level)")
            if j == 0:
                ax.set_ylabel("True relative width (95%)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=LOOK[m]["color"], marker=LOOK[m]["marker"], lw=2.4)
               for m in MEASURES_ORDER]
    handles += [Line2D([], [], color=VU_DARK_GREY, lw=1.0, ls="--"),
                Line2D([], [], color=VU_DARK_GREY, ls=":", marker="o", mfc="white",
                       mec=VU_DARK_GREY)]
    labels = MEASURES_ORDER + ["asymptotic formula at the true distribution",
                               f"< {MIN_EXPECTED_OBS} observations expected above the capital"]
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    if SHOW_TITLES:
        fig.suptitle("Student-t: true statistical price at matched capital",
                     color=VU_BURGUNDY, fontweight="bold")
    fig.tight_layout()
    save(fig, "sim_student_price")


def figure_student_ratio(st):
    """Part F: does the Pareto theorem predict the Student-t ranking?
    Width ratios ES/VaR and expectile/ES against the capital level (largest n):
    markers = simulation, dotted = asymptotic formula, dashed = Pareto limit, a = nu."""
    n = int(st.n.max())
    s = st[st.n == n]
    colours = {3.0: VU_PINK, 4.0: VU_BURGUNDY, 6.0: VU_DARK_GREY}
    markers = {3.0: "s", 4.0: "o", 6.0: "D"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    panels = (("ES", "VaR", "ES width / VaR width", 0),
              ("Expectile", "ES", "Expectile width / ES width", 1))
    for ax, (num, den, ttl, k) in zip(axes, panels):
        for nu in sorted(s.nu.unique()):
            c, mk = colours.get(nu, VU_MID_GREY), markers.get(nu, "o")
            sn = s[s.nu == nu]
            a_ = sn[sn.measure == num].sort_values("level")
            b_ = sn[sn.measure == den].sort_values("level")
            levs = a_.level.to_numpy()
            x = np.arange(len(levs))
            ax.plot(x, a_.true_rel_width.to_numpy() / b_.true_rel_width.to_numpy(),
                    color=c, marker=mk, lw=2.2, label=f"$\\nu$ = {nu:g}")
            ax.plot(x, a_.theory_rel_width.to_numpy() / b_.theory_rel_width.to_numpy(),
                    color=c, lw=1.2, ls=":")
            ax.axhline(pareto_limit_ratios(nu)[k], color=c, lw=1.0, ls="--")
        ax.axhline(1, color=VU_LIGHT_GREY, lw=2.5, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([f"ES-{l * 100:g}" for l in levs])
        ax.set_title(ttl, loc="left", fontweight="bold")
        ax.set_xlabel("Capital level (true ES at this level)")
        ax.set_ylabel("Ratio of true relative widths")
        note = ("above 1: VaR more precise\nbelow 1: ES more precise" if k == 0
                else "above 1: expectile less precise than ES")
        ax.set_title(note, loc="right", fontsize=8.5, color=VU_DARK_GREY)
    from matplotlib.lines import Line2D
    h, l = axes[0].get_legend_handles_labels()
    h += [Line2D([], [], color=VU_DARK_GREY, lw=1.2, ls=":"),
          Line2D([], [], color=VU_DARK_GREY, lw=1.0, ls="--")]
    l += ["dotted: asymptotic formula at the true distribution",
          "dashed: Pareto theorem with a = nu (deep-tail limit)"]
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, -0.08))
    if SHOW_TITLES:
        fig.suptitle(f"Does the Pareto theorem hold for Student-t? (n = {n}, markers = simulation)",
                     color=VU_BURGUNDY, fontweight="bold")
    fig.tight_layout()
    save(fig, "sim_student_ratio")


def load(name):
    path = HERE / name
    return pd.read_csv(path) if path.exists() else None


if __name__ == "__main__":
    if QUICK_TEST:
        ALPHAS[:], NS[:], LEVELS[:] = [3.0, 2.5], [200, 1000], [0.90, 0.95]

    if PLOT_ONLY:
        grid, vb = load("sim_grid.csv"), load("sim_var_bandwidth.csv")
        raw = load("sim_raw_estimates.csv")
        raw = _numeric_raw(raw) if raw is not None else None
        student = load("sim_student.csv")
        if student is not None:
            student_tables(student)
        if grid is None:
            raise SystemExit("sim_grid.csv not found - run with PLOT_ONLY = False first")
        if vb is not None:
            print_var_bandwidth(vb)
        if raw is not None:
            paper_style_table(raw)
    else:
        part_a()
        grid = part_b()
        if RUN_BOOTSTRAP:
            part_c(grid)
        vb = part_d() if RUN_VAR_BANDWIDTH else load("sim_var_bandwidth.csv")
        raw = part_e() if RUN_PAPER_STYLE else load("sim_raw_estimates.csv")
        raw = _numeric_raw(raw) if raw is not None else None
        student = part_f() if RUN_STUDENT else load("sim_student.csv")

    vu_style()
    banner("FIGURES")
    for n in sorted(grid.n.unique()):
        figure_price(grid, n)
    for lang in ("en", "lt"):                # thesis size, English + Lithuanian
        figure_winner_map(grid, lang=lang)
    figure_coverage(grid, vb=vb)
    if vb is not None:
        for lang in ("en", "lt"):
            figure_var_coverage(vb, lang=lang)
    if raw is not None:
        figure_boxplots(raw)
        figure_densities(raw, kind="true")       # does the theorem hold?
        if SHOW_PLUGIN_DENSITIES:
            figure_densities(raw, kind="plugin") # does the practical interval work?
    if student is not None:
        figure_student_price(student)            # Part F: Student-t
        figure_student_ratio(student)
        for lang in ("en", "lt"):
            figure_winner_map(student, key="nu", sym="ν", fname="sim_winner_map_student",
                              lang=lang)
    banner("DONE - all figures saved as PDF and PNG in " + str(HERE))
    if SHOW_FIGURE_WINDOWS:
        plt.show()