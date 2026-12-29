"""
SIMULATION STUDY (thesis, Chapter 6 and Appendix 2)
===================================================
On real data the true values of the risk measures are unknown, so precision can only
be estimated. Here samples are drawn from distributions whose true values are known
exactly. The real spread of the estimates and the real coverage of the confidence
intervals can therefore be measured.

Design: choose a distribution, a sample size n and a capital C = true ES at a level
tau. Set each measure to the level at which its TRUE value equals C. Draw R = 2000
samples, estimate the four measures in each, and compute
    true relative width   distance between the 2.5% and 97.5% quantiles of the 2000
                          estimates, divided by C      <- the main result: precision
    bias                  average estimate / C - 1
    coverage              share of the asymptotic 95% intervals that contain C

The script has six parts:                                           thesis
  PART A  Replication of Danielsson & Zhou (2016)                   Table 18
  PART B  Pareto losses, tail index a = 4, 3, 2.5, 2.2, 2           Table 5, Fig. 5
  PART C  Coverage of the bootstrap interval (part of the settings) (robustness.py)
  PART D  VaR interval: which density estimate works?               Tables 6, 7
  PART E  All single estimates for selected settings                Table 17
  PART F  Student-t losses, nu = 6, 4, 3                            Table 5, Fig. 6

How to run it
  python simulation.py            computes only the settings that are missing in the
                                  saved files and prints all tables. All results are
                                  already saved here, so this takes a few seconds. After
                                  deleting the sim_*.csv files everything is computed
                                  again (about 2 minutes on 4 processor cores).
  python simulation.py --verify   recomputes some settings from the beginning and compares
                                  them with the saved files (about 1 minute)
  python simulation.py --quick    small test of the whole script (100 samples per setting);
                                  its files go to the subfolder quick_test

The figures are drawn from the saved files by simulation_figures.py.

Output (this folder): simulation_output.txt (everything printed), sim_dz_table1.csv,
sim_grid.csv, sim_bootstrap.csv, sim_var_bandwidth.csv, sim_raw_estimates.csv,
sim_table_bias_sd_rmse.csv, sim_student.csv, and tables as sim_*.tex.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, quad, trapezoid
from scipy.optimize import brentq
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1. thesis scripts"))    # the shared modules are there
from output_tools import banner, latex_table, log_to  # noqa: E402
from risk_measures import (MEASURES, WEIGHT, Z95, density_paper_rule,  # noqa: E402
                           density_silverman, estimate, estimate_and_se, expectile_se, positions,
                           var_estimate, var_se_hall_sheather, var_se_paper_rule, weight_es,
                           weighted_mean_se)

# ===========================================================================
# SETTINGS (thesis, Table 16)
# ===========================================================================
QUICK = "--quick" in sys.argv
OUT = HERE / "quick_test" if QUICK else HERE
WORKERS = max(1, (os.cpu_count() or 2) - 2)              # processor cores used in parallel

R = 100 if QUICK else 2000                               # samples per setting
LEVELS = [0.90, 0.95] if QUICK else [0.80, 0.90, 0.95, 0.975, 0.99]   # C = true ES here
NS = [200, 1000] if QUICK else [200, 1000, 5000]         # sample sizes
ALPHAS = [3.0, 2.5] if QUICK else [4.0, 3.0, 2.5, 2.2, 2.0]           # Pareto tail index
STUDENT_NUS = [6.0, 4.0, 3.0]                            # Student-t tail index
# Part A: sample size, degrees of freedom and level, as in Danielsson & Zhou
DZ_SAMPLES = 200 if QUICK else 10_000
DZ_SETTINGS = [(n, nu, p) for n in (300, 1000, 12_500) for nu in (2.5, 5.0)
               for p in (0.99, 0.90)]
# Part C: samples per setting, and bootstrap resamples per sample
BOOT_R, BOOT_B = (30, 50) if QUICK else (300, 300)
BOOT_SETTINGS = [(a, n, tau) for a in (3.0, 2.5) for n in (200, 1000) for tau in (0.90, 0.95)]
# Part D
VAR_NS = [200, 1000] if QUICK else [200, 1000, 5000, 20_000]
VAR_LEVELS = [0.90, 0.95]
# Part E: a lighter tail and one similar to the storms
RAW_ALPHAS = [3.0, 2.5] if QUICK else [4.0, 2.5]
RAW_LEVELS = [0.90, 0.95] if QUICK else [0.90, 0.975]


# ===========================================================================
# PARETO DISTRIBUTION, F(x) = 1 - x^(-a) for x >= 1: TRUE VALUES
# ===========================================================================
def pareto_quantile(u, a):
    """True VaR at level u. With uniform random u it also generates Pareto losses."""
    return (1 - u) ** (-1 / a)


def pareto_es(tau, a):
    """True ES."""
    return a / (a - 1) * pareto_quantile(tau, a)


def pareto_extremile(tau, a):
    """True extremile: integral of Q(u) r u^(r-1) over (0, 1), computed with s = 1 - u."""
    r = np.log(0.5) / np.log(tau)
    return quad(lambda s: r * (1 - s) ** (r - 1) * s ** (-1 / a), 0, 1,
                limit=500, points=[1e-6, 1e-4, 1e-2])[0]


def pareto_expectile(delta, a):
    """True expectile: root of delta E[(X-c)+] = (1-delta) E[(c-X)+]."""
    mean = a / (a - 1)

    def excess(c):                                              # E[(X - c)+] for c >= 1
        return c ** (1 - a) / (a - 1)
    return brentq(lambda c: delta * excess(c) - (1 - delta) * (c - mean + excess(c)), 1.0, 1e9)


def pareto_level(name, C, a):
    """The level at which the TRUE value of the measure equals the capital C."""
    if name == "VaR":
        return 1 - C ** (-a)
    if name == "ES":
        return brentq(lambda t: pareto_es(t, a) - C, 1e-9, 1 - 1e-12)
    if name == "Extremile":
        hi = 0.99999
        while pareto_extremile(hi, a) < C:                      # raise the upper bound if needed
            hi = 1 - (1 - hi) / 10
        return brentq(lambda t: pareto_extremile(t, a) - C, 0.5, hi, xtol=1e-12)
    return brentq(lambda d: pareto_expectile(d, a) - C, 0.5, 1 - 1e-12, xtol=1e-14)


# ===========================================================================
# STUDENT-t DISTRIBUTION WITH nu DEGREES OF FREEDOM: TRUE VALUES
# Its tail index equals nu, so nu plays the role of the Pareto a.
# ===========================================================================
def t_excess(c, nu):
    """E[(X - c)+] = (nu + c^2) / (nu - 1) f(c) - c P(X > c)."""
    return (nu + c * c) / (nu - 1) * student_t.pdf(c, nu) - c * student_t.sf(c, nu)


def t_es(tau, nu):
    """True ES (formula in Section 6.1 of the thesis)."""
    q = student_t.ppf(tau, nu)
    return student_t.pdf(q, nu) / (1 - tau) * (nu + q ** 2) / (nu - 1)


def t_extremile(tau, nu):
    """True extremile, integral of Q(v^(1/r)) over (0, 1) (substitution v = u^r)."""
    r = np.log(0.5) / np.log(tau)
    return quad(lambda v: student_t.ppf(v ** (1 / r), nu), 0, 1, limit=500)[0]


def t_expectile(delta, nu):
    """True expectile. Because the mean is 0, E[(c - X)+] = c + E[(X - c)+]."""
    def balance(c):
        return delta * t_excess(c, nu) - (1 - delta) * (c + t_excess(c, nu))
    hi = 10.0
    while balance(hi) > 0:
        hi *= 10
    return brentq(balance, 0.0, hi, xtol=1e-12)


def t_level(name, C, nu):
    """The level at which the TRUE value of the measure equals the capital C."""
    if name == "VaR":
        return student_t.cdf(C, nu)
    if name == "ES":
        return brentq(lambda t: t_es(t, nu) - C, 0.01, 1 - 1e-12, xtol=1e-14)
    if name == "Extremile":
        hi = 0.99999
        while t_extremile(hi, nu) < C:
            hi = 1 - (1 - hi) / 10
        return brentq(lambda t: t_extremile(t, nu) - C, 0.5, hi, xtol=1e-12)
    return brentq(lambda d: t_expectile(d, nu) - C, 0.5, 1 - 1e-12, xtol=1e-14)


def t_asymptotic_sd(name, level, nu):
    """sigma of Theorem 3.6 at the TRUE Student-t distribution (nothing is estimated).
    Compared with the simulated spread in Part F."""
    def pdf(x):
        return student_t.pdf(x, nu)
    if name == "VaR":
        return np.sqrt(level * (1 - level)) / pdf(student_t.ppf(level, nu))
    if name == "ES":
        q = student_t.ppf(level, nu)
        m1 = t_es(level, nu) - q                                # E[X - q | X > q]
        m2 = quad(lambda x: (x - q) ** 2 * pdf(x), q, np.inf, limit=200)[0] / (1 - level)
        return np.sqrt((m2 - m1 * m1 + level * m1 * m1) / (1 - level))
    if name == "Expectile":
        e = t_expectile(level, nu)
        F = student_t.cdf(e, nu)
        above = quad(lambda x: (x - e) ** 2 * pdf(x), e, np.inf, limit=200)[0]
        below = nu / (nu - 2) + e * e - above                   # E(X - e)^2 = Var X + e^2
        denominator = level * (1 - F) + (1 - level) * F
        return np.sqrt(level ** 2 * above + (1 - level) ** 2 * below) / denominator
    # extremile: the double integral of Theorem 3.6 on the grid x = sinh(s), which is
    # dense in the centre and reaches far into both tails
    r = np.log(0.5) / np.log(level)
    s = np.linspace(-12, 16, 400_001)
    x = np.sinh(s)
    F, S = student_t.cdf(x, nu), student_t.sf(x, nu)
    w = r * F ** (r - 1) * np.cosh(s)                           # d(F(x)) dx/ds
    inner = cumulative_trapezoid(w * F, s, initial=0)
    return np.sqrt(2 * trapezoid(w * S * inner, s))


# ===========================================================================
# HELPERS
# ===========================================================================
def sorted_samples(rng, n, count, draw):
    """Yields `count` sorted samples of size n; draw(rng, shape) makes the losses.
    They are drawn in blocks of at most a million numbers to save memory."""
    block = max(1, 1_000_000 // n)
    for start in range(0, count, block):
        yield from np.sort(draw(rng, (min(block, count - start), n)), axis=1)


def pareto_draw(a):
    """Function that draws Pareto losses with tail index a."""
    return lambda rng, shape: pareto_quantile(rng.random(shape), a)


def student_draw(nu):
    """Function that draws Student-t losses with nu degrees of freedom."""
    return lambda rng, shape: student_t.rvs(nu, size=shape, random_state=rng)


def middle_95(values):
    """Distance between the 2.5% and 97.5% quantiles."""
    lo, hi = np.percentile(values, [2.5, 97.5])
    return hi - lo


def run_missing(file, keys, settings, worker, columns=None):
    """Runs worker(setting) in parallel for every setting that is not yet in the saved
    file. The file is saved after every setting, so a stopped run can be continued."""
    path = OUT / file
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    saved = set() if done.empty else set(done[keys].itertuples(index=False, name=None))
    todo = [s for s in settings if s not in saved]
    print(f"{file}: {len(settings)} settings, {len(todo)} to compute")
    if todo:
        with ProcessPoolExecutor(WORKERS) as pool:
            for k, rows in enumerate(pool.map(worker, todo), 1):
                done = pd.concat([done, pd.DataFrame(rows, columns=columns)], ignore_index=True)
                done.to_csv(path, index=False)
                print(f"  [{k}/{len(todo)}] {dict(zip(keys, todo[k - 1]))} done")
    return done


# ===========================================================================
# PART A - REPLICATION OF DANIELSSON & ZHOU (2016), Table 1 (thesis, Table 18)
# VaR and ES at the SAME level p for Student-t losses. Reported is the standard
# deviation of estimate / truth. The agreement shows that the simulation is correct.
# ===========================================================================
DZ_PUBLISHED = {  # (n, nu, p): published standard deviations (VaR, ES)
    (300, 2.5, 0.99): (0.33, 0.56), (300, 2.5, 0.90): (0.11, 0.20),
    (300, 5.0, 0.99): (0.18, 0.22), (300, 5.0, 0.90): (0.09, 0.10),
    (1000, 2.5, 0.99): (0.15, 0.31), (1000, 2.5, 0.90): (0.06, 0.11),
    (1000, 5.0, 0.99): (0.09, 0.12), (1000, 5.0, 0.90): (0.05, 0.05),
    (12500, 2.5, 0.99): (0.04, 0.09), (12500, 2.5, 0.90): (0.02, 0.03),
    (12500, 5.0, 0.99): (0.02, 0.03), (12500, 5.0, 0.90): (0.01, 0.02),
}


def dz_setting(setting):
    """One setting (n, nu, p): standard deviation and 99% interval of estimate / truth."""
    n, nu, p = setting
    rng = np.random.default_rng([int(n), int(nu * 10), int(p * 100)])
    var_true, es_true = student_t.ppf(p, nu), t_es(p, nu)
    k = min(max(int(np.ceil(p * (n + 1))), 1), n)               # VaR = k-th smallest loss
    w = weight_es(positions(n), p)
    var_ratio, es_ratio = [], []
    block = max(1, 2_000_000 // n)
    for start in range(0, DZ_SAMPLES, block):
        shape = (min(block, DZ_SAMPLES - start), n)
        xs = np.sort(student_t.rvs(nu, size=shape, random_state=rng), axis=1)
        var_ratio.append(xs[:, k - 1] / var_true)
        es_ratio.append((xs @ w) / w.sum() / es_true)
    row = dict(n=n, nu=nu, p=p)
    for name, parts in (("VaR", var_ratio), ("ES", es_ratio)):
        ratio = np.concatenate(parts)
        row[f"{name}_se"] = ratio.std()
        row[f"{name}_lo"], row[f"{name}_hi"] = np.percentile(ratio, [0.5, 99.5])
    row["more_precise"] = "VaR" if row["VaR_se"] < row["ES_se"] else "ES"
    return [row]


def part_a():
    """Prints our standard deviations next to the published ones."""
    banner(f"PART A - DANIELSSON & ZHOU (2016), TABLE 1, {DZ_SAMPLES} samples per setting")
    res = run_missing("sim_dz_table1.csv", ["n", "nu", "p"], DZ_SETTINGS, dz_setting)
    print(f"\n{'n':>6}{'nu':>5}{'p':>6} | {'VaR sd':>7}{'(paper)':>8} {'99% interval':>14}"
          f" | {'ES sd':>6}{'(paper)':>8} {'99% interval':>14}")
    for _, r in res.iterrows():
        var_paper, es_paper = DZ_PUBLISHED[(int(r.n), r.nu, r.p)]
        print(f"{int(r.n):>6}{r.nu:>5}{r.p:>6} | {r.VaR_se:>7.2f}{var_paper:>8.2f} "
              f"{f'[{r.VaR_lo:.2f}, {r.VaR_hi:.2f}]':>14} | {r.ES_se:>6.2f}{es_paper:>8.2f} "
              f"{f'[{r.ES_lo:.2f}, {r.ES_hi:.2f}]':>14}")
    print("sd = standard deviation of estimate / truth; interval = 0.5% and 99.5% quantiles")


# ===========================================================================
# PART B - PARETO LOSSES AT EQUAL CAPITAL (thesis, Table 5 and Figure 5)
# ===========================================================================
def simulate_setting(rng, n, C, levels, draw):
    """R samples: estimates and standard errors of the four measures."""
    est = {m: np.empty(R) for m in MEASURES}
    se = {m: np.empty(R) for m in MEASURES}
    for r, xs in enumerate(sorted_samples(rng, n, R, draw)):
        for m in MEASURES:
            est[m][r], se[m][r] = estimate_and_se(m, xs, levels[m])
    return est, se


def pareto_setting(setting):
    """One setting (n, a, tau): one result row per measure. true_rel_width is the main result;
    formula_coverage and formula_rel_width describe the asymptotic 95% interval."""
    n, a, tau = setting
    rng = np.random.default_rng([int(a * 10), n, int(tau * 1000)])
    C = pareto_es(tau, a)
    levels = {m: pareto_level(m, C, a) for m in MEASURES}
    est, se = simulate_setting(rng, n, C, levels, pareto_draw(a))
    return [dict(alpha=a, n=n, level=tau, capital=C, measure=m, param=levels[m],
                 true_rel_width=middle_95(est[m]) / C,
                 bias=est[m].mean() / C - 1,
                 formula_coverage=np.mean(np.abs(est[m] - C) <= Z95 * se[m]),
                 formula_rel_width=np.mean(2 * Z95 * se[m]) / C,
                 obs_above=n * (1 - levels["VaR"])) for m in MEASURES]


def print_widths(res, tail_column):
    """Table of true widths; in brackets the coverage of the asymptotic interval."""
    cells = res.assign(cell=[f"{w:.1%} ({c:.0%})" for w, c in
                             zip(res.true_rel_width, res.formula_coverage)])
    for n, sub in cells.groupby("n"):
        print(f"\nn = {n}: true relative width at equal capital "
              "(in brackets: coverage of the asymptotic 95% interval)")
        table = sub.pivot(index=[tail_column, "level"], columns="measure", values="cell")[MEASURES]
        table["obs. above C"] = sub.groupby([tail_column, "level"]).obs_above.first().round(1)
        print(table.to_string())


def part_b():
    """Computes (or loads) all Pareto settings, prints the widths and returns the results."""
    banner(f"PART B - PARETO LOSSES AT EQUAL CAPITAL, R = {R} (Table 5, Figure 5)")
    res = run_missing("sim_grid.csv", ["n", "alpha", "level"],
                      [(n, a, tau) for n in NS for a in ALPHAS for tau in LEVELS], pareto_setting)
    print_widths(res, "alpha")
    return res


# ===========================================================================
# PART C - COVERAGE OF THE BOOTSTRAP INTERVAL
# Slow, because every sample needs its own bootstrap; therefore only 8 settings
# with 300 samples and 300 resamples each. Used in Check 1 of robustness.py.
# ===========================================================================
def bootstrap_setting(setting):
    """One setting (a, n, tau): share of the bootstrap intervals that contain the true capital,
    and their average relative width."""
    a, n, tau = setting
    rng = np.random.default_rng([int(a * 10), n, int(tau * 1000), 7])
    C = pareto_es(tau, a)
    levels = {m: pareto_level(m, C, a) for m in MEASURES}
    hits = {m: 0 for m in MEASURES}
    widths = {m: [] for m in MEASURES}
    for _ in range(BOOT_R):
        x = pareto_quantile(rng.random(n), a)
        resamples = np.sort(x[rng.integers(0, n, (BOOT_B, n))], axis=1)
        for m in MEASURES:
            lo, hi = np.percentile([estimate(m, s, levels[m]) for s in resamples], [2.5, 97.5])
            hits[m] += lo <= C <= hi
            widths[m].append((hi - lo) / C)
    return [dict(alpha=a, n=n, level=tau, measure=m, boot_coverage=hits[m] / BOOT_R,
                 boot_rel_width=np.mean(widths[m])) for m in MEASURES]


def part_c(grid):
    """Prints the coverage of the bootstrap interval next to that of the asymptotic interval."""
    banner(f"PART C - BOOTSTRAP COVERAGE, {BOOT_R} samples x {BOOT_B} resamples")
    keys = ["alpha", "n", "level"]
    res = run_missing("sim_bootstrap.csv", keys, BOOT_SETTINGS, bootstrap_setting)
    merged = res.merge(grid, on=keys + ["measure"])
    for column, title in (("formula_coverage", "asymptotic interval"),
                          ("boot_coverage", "bootstrap interval")):
        print(f"\ncoverage of the {title}:")
        print(merged.pivot(index=keys, columns="measure", values=column)[MEASURES]
              .map(lambda v: f"{v:.0%}").to_string())


# ===========================================================================
# PART D - VaR INTERVAL: WHICH DENSITY ESTIMATE WORKS? (thesis, Tables 6 and 7)
# The variance of the VaR estimator, p(1-p) / f(q)^2, needs the density f at the
# quantile q. The coverage of the 95% interval is measured with four choices:
#   paper rule      kernel estimate whose window holds at least 10% of the losses
#   Silverman       kernel estimate with the usual bandwidth
#   Hall-Sheather   slope of the empirical quantile function (used in the thesis)
#   true f          the exact Pareto density, for comparison
# ===========================================================================
def var_density_setting(setting):
    """One setting (n, a, tau): coverage of the VaR interval with each of the four densities."""
    n, a, tau = setting
    rng = np.random.default_rng([int(a * 10), n, int(tau * 1000), 11])
    C = pareto_es(tau, a)
    p = pareto_level("VaR", C, a)
    true_density = a * C ** (-a - 1)
    hits = {"paper rule": 0, "Silverman": 0, "Hall-Sheather": 0, "true f": 0}
    for xs in sorted_samples(rng, n, R, pareto_draw(a)):
        q = var_estimate(xs, p)
        root = np.sqrt(p * (1 - p) / n)
        standard_errors = {"paper rule": root / density_paper_rule(xs, q),
                           "Silverman": root / density_silverman(xs, q),
                           "Hall-Sheather": var_se_hall_sheather(xs, p),
                           "true f": root / true_density}
        for method, se in standard_errors.items():
            hits[method] += abs(q - C) <= Z95 * se
    return [dict(alpha=a, n=n, level=tau, density=method, coverage=h / R)
            for method, h in hits.items()]


def part_d():
    """Prints the coverage by density estimate, tail index, capital level and sample size."""
    banner(f"PART D - COVERAGE OF THE VaR INTERVAL BY DENSITY ESTIMATE, R = {R} (Tables 6, 7)")
    res = run_missing("sim_var_bandwidth.csv", ["n", "alpha", "level"],
                      [(n, a, tau) for n in VAR_NS for a in ALPHAS for tau in VAR_LEVELS],
                      var_density_setting)
    for method in ("paper rule", "Silverman", "Hall-Sheather", "true f"):
        table = res[res.density == method].pivot(index=["alpha", "level"], columns="n",
                                                 values="coverage")
        print(f"\n{method}: coverage of the 95% interval by sample size n")
        print(table.map(lambda v: f"{v:.1%}").to_string())
    return res


# ===========================================================================
# PART E - ALL SINGLE ESTIMATES FOR SELECTED SETTINGS (thesis, Table 17)
# Every estimate is saved, so the whole distribution can be studied. Columns:
#   ratio    estimate / true capital
#   z        (estimate - C) / s.e. computed from the sample (VaR: Hall-Sheather)
#   z_paper  the same, for VaR with the density rule of the paper
#   z_true   (estimate - C) / s.e. at the true distribution (as in Figures 2 and 5
#            of Debrauwer et al.); N(0, 1) if the asymptotic theory holds at this n
# ===========================================================================
RAW_COLUMNS = ["alpha", "n", "level", "measure", "ratio", "z", "z_paper", "z_true"]


def se_at_true_distribution(name, level, a, n, big):
    """Asymptotic s.e. for sample size n at the true Pareto distribution; the very
    large sample `big` stands in for the true distribution."""
    if name == "VaR":
        density = a * pareto_quantile(level, a) ** (-a - 1)
        return np.sqrt(level * (1 - level) / n) / density
    se = expectile_se(big, level) if name == "Expectile" else \
        weighted_mean_se(big, WEIGHT[name], level)
    return se * np.sqrt(len(big) / n)


def raw_setting(setting):
    """One setting (a, n, tau): one row for every sample and measure (columns above)."""
    a, n, tau = setting
    rng = np.random.default_rng([int(a * 10), n, int(tau * 1000), 21])
    C = pareto_es(tau, a)
    levels = {m: pareto_level(m, C, a) for m in MEASURES}
    big = np.sort(pareto_quantile(np.random.default_rng([int(a * 10), 99]).random(1_000_000), a))
    se_true = {m: se_at_true_distribution(m, levels[m], a, n, big) for m in MEASURES}
    rows = []
    for xs in sorted_samples(rng, n, R, pareto_draw(a)):
        for m in MEASURES:
            est, se = estimate_and_se(m, xs, levels[m])
            se_paper = var_se_paper_rule(xs, levels[m]) if m == "VaR" else se
            rows.append((a, n, tau, m, est / C, (est - C) / se, (est - C) / se_paper,
                         (est - C) / se_true[m]))
    return rows


def part_e():
    """Table of the bias, standard deviation, RMSE and coverage from the single estimates."""
    banner(f"PART E - ALL ESTIMATES FOR SELECTED SETTINGS, R = {R} (Table 17)")
    raw = run_missing("sim_raw_estimates.csv", ["alpha", "n", "level"],
                      [(a, n, tau) for a in RAW_ALPHAS for n in NS for tau in RAW_LEVELS],
                      raw_setting, RAW_COLUMNS)
    g = raw.groupby(["alpha", "n", "level", "measure"])

    def share(column, condition):
        return g[column].apply(lambda v: np.mean(condition(v)))
    table = pd.DataFrame({
        "bias": g.ratio.mean() - 1,
        "sd": g.ratio.std(),
        "rmse": g.ratio.apply(lambda r: np.sqrt(np.mean((r - 1) ** 2))),
        "coverage": share("z", lambda z: np.abs(z) <= Z95),
        "coverage_paper_rule": share("z_paper", lambda z: np.abs(z) <= Z95),
        "below_truth": share("ratio", lambda r: r < 1),       # 50% if symmetric
        "miss_low": share("z_true", lambda z: z < -Z95),      # 2.5% each if normal
        "miss_high": share("z_true", lambda z: z > Z95)}).reset_index()
    table["measure"] = pd.Categorical(table.measure, MEASURES, ordered=True)
    table = table.sort_values(["level", "alpha", "n", "measure"])
    table.to_csv(OUT / "sim_table_bias_sd_rmse.csv", index=False)
    print("\ncoverage: asymptotic 95% interval (VaR: Hall-Sheather); bias, sd and rmse of "
          "estimate / truth")
    print(table.to_string(index=False, formatters={
        c: "{:.1%}".format for c in table.columns[4:]}))

    # LaTeX draft of the main columns
    lines = [r"\begin{tabular}{rrlrrrr}", r"\hline",
             r"$a$ & $n$ & measure & bias & s.d. & RMSE & coverage \\", r"\hline"]
    for tau in RAW_LEVELS:
        lines.append(rf"\multicolumn{{7}}{{l}}{{capital = true ES-{tau * 100:g}}} \\")
        for _, r in table[table.level == tau].iterrows():
            lines.append(f"{r.alpha:g} & {int(r.n)} & {r.measure} & {r.bias:+.1%} & "
                         f"{r.sd:.1%} & {r.rmse:.1%} & {r.coverage:.0%} \\\\".replace("%", r"\%"))
    lines += [r"\hline", r"\end{tabular}"]
    (OUT / "sim_table_bias_sd_rmse.tex").write_text("\n".join(lines) + "\n")


# ===========================================================================
# PART F - STUDENT-t LOSSES (thesis, Table 5 and Figure 6)
# Same design as Part B. Unlike the Pareto distribution, Student-t has a centre and a
# left tail, like financial data. If the order of the measures is the same, it does not
# depend on the chosen family but on the heaviness of the tail.
# ===========================================================================
def student_setting(setting):
    """One setting (n, nu, tau): the same results as pareto_setting, and in addition the width
    predicted by the asymptotic theory at the true distribution."""
    n, nu, tau = setting
    rng = np.random.default_rng([int(nu * 10), n, int(tau * 1000), 7])
    C = t_es(tau, nu)
    levels = {m: t_level(m, C, nu) for m in MEASURES}
    est, se = simulate_setting(rng, n, C, levels, student_draw(nu))
    return [dict(nu=nu, n=n, level=tau, capital=C, measure=m, param=levels[m],
                 true_rel_width=middle_95(est[m]) / C,
                 # width predicted by the asymptotic theory, for comparison
                 theory_rel_width=2 * Z95 * t_asymptotic_sd(m, levels[m], nu) / np.sqrt(n) / C,
                 bias=est[m].mean() / C - 1,
                 formula_coverage=np.mean(np.abs(est[m] - C) <= Z95 * se[m]),
                 obs_above=n * student_t.sf(C, nu)) for m in MEASURES]


def pareto_limit_ratios(a):
    """Ratios of the asymptotic widths at equal capital for a pure power tail with
    index a, far in the tail: (ES / VaR, expectile / ES)."""
    es_var = np.sqrt(2 * (a - 1) / (a - 2) * ((a - 1) / a) ** a)
    return es_var, (a / (a - 1)) ** (a / 2)


def part_f():
    """Prints and saves the widths for Student-t losses and compares their ratios with theory."""
    banner(f"PART F - STUDENT-t LOSSES AT EQUAL CAPITAL, R = {R} (Table 5, Figure 6)")
    res = run_missing("sim_student.csv", ["n", "nu", "level"],
                      [(n, nu, tau) for n in NS for nu in STUDENT_NUS for tau in LEVELS],
                      student_setting)
    print_widths(res, "nu")

    # --- the main widths as a LaTeX draft
    show = res[(res.n >= 1000) & res.level.isin([0.90, 0.975, 0.99])]
    widths = show.pivot(index=["nu", "n", "level"], columns="measure",
                        values="true_rel_width")[MEASURES].reset_index()
    widths = widths.sort_values(["nu", "n", "level"], ascending=[False, True, True])
    latex_table(widths, OUT / "sim_student_widths.tex",
                "True relative width of the 95\\% interval "
                "at equal capital, Student-t losses", "tab:sim-student",
                fmt={**{m: "{:.1%}".format for m in MEASURES}, "nu": "{:g}".format,
                     "n": "{:.0f}".format, "level": "{:g}".format})

    # --- ratios of the widths: simulation, asymptotic formula, limit for a pure power tail
    n = int(res.n.max())
    rows = []
    for (nu, tau), s in res[(res.n == n) & res.level.isin([0.90, 0.975, 0.99])].groupby(
            ["nu", "level"]):
        s = s.set_index("measure")
        row = {"nu": f"{nu:g}", "Capital": f"ES-{tau * 100:g}"}
        for (top, bottom), limit in zip((("ES", "VaR"), ("Expectile", "ES")),
                                        pareto_limit_ratios(nu)):
            for column, label in (("true_rel_width", "sim."), ("theory_rel_width", "formula")):
                row[f"{top}/{bottom} {label}"] = f"{s[column][top] / s[column][bottom]:.2f}"
            row[f"{top}/{bottom} limit"] = f"{limit:.2f}"
        rows.append(row)
    ratios = pd.DataFrame(rows)
    print(f"\nratios of the widths, n = {n}: simulated / asymptotic formula / "
          "limit far in the tail")
    print(ratios.to_string(index=False))
    latex_table(ratios, OUT / "sim_student_ratios.tex", f"Width ratios at equal capital, "
                f"Student-t, n = {n}: simulation, asymptotic formula at the true distribution, "
                "and the limit for a Pareto tail (ES/VaR below 1: ES more precise)",
                "tab:sim-student-ratio")


# ===========================================================================
# CHECK THAT THE SAVED RESULTS CAN BE REPRODUCED (python simulation.py --verify)
# ===========================================================================
def verify():
    """Recomputes a few settings of every part and compares them with the saved files."""
    banner("VERIFY - recomputed settings against the saved files")
    checks = [("A", "sim_dz_table1.csv", ["n", "nu", "p"], dz_setting,
               [(300, 2.5, 0.99), (1000, 5.0, 0.90)], None),
              ("B", "sim_grid.csv", ["n", "alpha", "level"], pareto_setting,
               [(200, 4.0, 0.90), (200, 2.0, 0.99), (1000, 3.0, 0.95)], None),
              ("C", "sim_bootstrap.csv", ["alpha", "n", "level"], bootstrap_setting,
               [(3.0, 200, 0.90)], None),
              ("D", "sim_var_bandwidth.csv", ["n", "alpha", "level"], var_density_setting,
               [(200, 3.0, 0.90), (1000, 2.2, 0.95)], None),
              ("E", "sim_raw_estimates.csv", ["alpha", "n", "level"], raw_setting,
               [(4.0, 200, 0.90)], RAW_COLUMNS),
              ("F", "sim_student.csv", ["n", "nu", "level"], student_setting,
               [(200, 4.0, 0.975), (1000, 3.0, 0.90)], None)]
    all_equal = True
    for part, file, keys, worker, settings, columns in checks:
        saved = pd.read_csv(HERE / file)
        with ProcessPoolExecutor(WORKERS) as pool:
            results = list(pool.map(worker, settings))
        for setting, rows in zip(settings, results):
            new = pd.DataFrame(rows, columns=columns).select_dtypes("number")
            chosen = np.all([np.isclose(saved[k], v) for k, v in zip(keys, setting)], axis=0)
            old = saved.loc[chosen, new.columns]
            difference = np.abs(new.to_numpy() - old.to_numpy()).max()
            equal = difference < 1e-6
            all_equal &= bool(equal)
            print(f"Part {part}  {str(dict(zip(keys, setting))):<42} largest difference "
                  f"{difference:.1e}  {'OK' if equal else 'DIFFERENT'}")
    print("all recomputed settings agree with the saved files" if all_equal
          else "WARNING: some results differ from the saved files")


def main():
    """Runs Parts A to F in order."""
    part_a()
    grid = part_b()
    part_c(grid)
    part_d()
    part_e()
    part_f()
    banner("DONE - now run simulation_figures.py to draw the figures")


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify()
    else:
        OUT.mkdir(exist_ok=True)
        with log_to(OUT / "simulation_output.txt"):
            main()
