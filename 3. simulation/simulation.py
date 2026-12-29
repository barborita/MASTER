"""
SIMULATION STUDY (thesis, Chapter 6 and Appendix 2)
On real data the true values of the risk measures are unknown, so precision can only
be estimated. Here samples are drawn from distributions whose true values are known
exactly. The real spread of the estimates and the real coverage of the confidence
intervals can therefore be measured.

Design: choose a distribution, a sample size n and a capital C = true ES at a level
tau. Set each measure to the level at which its TRUE value equals C. Draw R = 2000
samples, estimate the four measures in each, and compute
    true relative width   distance between the 2.5% and 97.5% quantiles of the 2000
                          estimates, divided by C      <- the main result: precision
    coverage              share of the asymptotic 95% intervals that contain C

The script has five parts:                                          thesis
  PART A  Replication of Danielsson & Zhou (2016)                   Table 18
  PART B  Pareto losses, tail index a = 4, 3, 2.5, 2.2, 2           Table 5, Fig. 5
  PART C  Student-t losses, nu = 6, 4, 3                            Table 5, Fig. 6
  PART D  VaR interval with two density estimates                   Tables 6, 7
  PART E  Coverage of the intervals of all four measures            Table 17

How to run it
  python simulation.py            computes only the settings that are missing in the
                                  saved files and prints all tables. All results are
                                  already saved here, so this takes a few seconds. After
                                  deleting the sim_*.csv files everything is computed
                                  again (about 2 minutes on 4 processor cores).
  python simulation.py --verify   recomputes some settings from the beginning and compares
                                  them with the saved files

The figures are drawn from the saved files by simulation_figures.py.

Output (this folder): simulation_output.txt (everything printed), sim_dz_table1.csv,
sim_grid.csv, sim_student.csv, sim_var_bandwidth.csv, sim_coverage.csv.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import t as student_t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1. thesis scripts"))    # the shared modules are there
from output_tools import heading, log_to  # noqa: E402
from risk_measures import (MEASURES, Z95, density_paper_rule, estimate,  # noqa: E402
                           estimate_and_se, positions, var_estimate, var_se_hall_sheather,
                           weight_es)

# SETTINGS (thesis, Table 16)

WORKERS = max(1, (os.cpu_count() or 2) - 2)              # processor cores used in parallel
R = 2000                                                 # samples per setting
LEVELS = [0.80, 0.90, 0.95, 0.975, 0.99]                 # the capital C = true ES at this level
NS = [200, 1000, 5000]                                   # sample sizes
ALPHAS = [4.0, 3.0, 2.5, 2.2, 2.0]                       # Pareto tail index
STUDENT_NUS = [6.0, 4.0, 3.0]                            # Student-t tail index
# Part A: sample size, degrees of freedom and level, as in Danielsson & Zhou
DZ_SAMPLES = 10_000
DZ_SETTINGS = [(n, nu, p) for n in (300, 1000, 12_500) for nu in (2.5, 5.0)
               for p in (0.99, 0.90)]
# Part D
VAR_NS = [200, 1000, 5000, 20_000]
VAR_LEVELS = [0.90, 0.95]
# Part E: a lighter tail and one similar to the storms
COVERAGE_ALPHAS = [4.0, 2.5]
COVERAGE_LEVELS = [0.90, 0.975]


# PARETO DISTRIBUTION, F(x) = 1 - x^(-a) for x >= 1: TRUE VALUES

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


# STUDENT-t DISTRIBUTION WITH nu DEGREES OF FREEDOM: TRUE VALUES
# Its tail index equals nu, so nu plays the role of the Pareto a.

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


# HELPERS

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


def run_missing(file, keys, settings, worker):
    """Runs worker(setting) in parallel for every setting that is not yet in the saved
    file. The file is saved after every setting, so a stopped run can be continued."""
    path = HERE / file
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    saved = set() if done.empty else set(done[keys].itertuples(index=False, name=None))
    todo = [s for s in settings if s not in saved]
    print(f"{file}: {len(settings)} settings, {len(todo)} to compute")
    if todo:
        with ProcessPoolExecutor(WORKERS) as pool:
            for k, rows in enumerate(pool.map(worker, todo), 1):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done.to_csv(path, index=False)
                print(f"  [{k}/{len(todo)}] {dict(zip(keys, todo[k - 1]))} done")
    return done


# PART A - REPLICATION OF DANIELSSON & ZHOU (2016), Table 1 (thesis, Table 18)
# VaR and ES at the SAME level p for Student-t losses. Reported is the standard
# deviation of estimate / truth. The agreement shows that the simulation is correct.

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
    heading(f"PART A - DANIELSSON & ZHOU (2016), TABLE 1, {DZ_SAMPLES} samples per setting")
    res = run_missing("sim_dz_table1.csv", ["n", "nu", "p"], DZ_SETTINGS, dz_setting)
    print(f"\n{'n':>6}{'nu':>5}{'p':>6} | {'VaR sd':>7}{'(paper)':>8} {'99% interval':>14}"
          f" | {'ES sd':>6}{'(paper)':>8} {'99% interval':>14}")
    for _, r in res.iterrows():
        var_paper, es_paper = DZ_PUBLISHED[(int(r.n), r.nu, r.p)]
        print(f"{int(r.n):>6}{r.nu:>5}{r.p:>6} | {r.VaR_se:>7.2f}{var_paper:>8.2f} "
              f"{f'[{r.VaR_lo:.2f}, {r.VaR_hi:.2f}]':>14} | {r.ES_se:>6.2f}{es_paper:>8.2f} "
              f"{f'[{r.ES_lo:.2f}, {r.ES_hi:.2f}]':>14}")
    print("sd = standard deviation of estimate / truth; interval = 0.5% and 99.5% quantiles")


# PART B - PARETO LOSSES AT EQUAL CAPITAL (thesis, Table 5 and Figure 5)

def true_widths(rng, n, C, levels, draw):
    """Draws R samples and returns the true relative width of every measure: the middle 95%
    of the R estimates, divided by the capital C."""
    est = {m: np.empty(R) for m in MEASURES}
    for r, xs in enumerate(sorted_samples(rng, n, R, draw)):
        for m in MEASURES:
            est[m][r] = estimate(m, xs, levels[m])
    return {m: middle_95(est[m]) / C for m in MEASURES}


def pareto_setting(setting):
    """One setting (n, a, tau): one result row per measure."""
    n, a, tau = setting
    rng = np.random.default_rng([int(a * 10), n, int(tau * 1000)])
    C = pareto_es(tau, a)
    levels = {m: pareto_level(m, C, a) for m in MEASURES}
    widths = true_widths(rng, n, C, levels, pareto_draw(a))
    return [dict(alpha=a, n=n, level=tau, capital=C, measure=m, param=levels[m],
                 true_rel_width=widths[m], obs_above=n * (1 - levels["VaR"]))
            for m in MEASURES]


def print_widths(res, tail_column):
    """Table of the true widths, one block per sample size."""
    for n, sub in res.groupby("n"):
        print(f"\nn = {n}: true relative width at equal capital")
        table = sub.pivot(index=[tail_column, "level"], columns="measure",
                          values="true_rel_width")[MEASURES].map(lambda v: f"{v:.1%}")
        table["obs. above C"] = sub.groupby([tail_column, "level"]).obs_above.first().round(1)
        print(table.to_string())


def part_b():
    """Computes (or loads) all Pareto settings and prints the widths."""
    heading(f"PART B - PARETO LOSSES AT EQUAL CAPITAL, R = {R} (Table 5, Figure 5)")
    res = run_missing("sim_grid.csv", ["n", "alpha", "level"],
                      [(n, a, tau) for n in NS for a in ALPHAS for tau in LEVELS], pareto_setting)
    print_widths(res, "alpha")


# PART C - STUDENT-t LOSSES AT EQUAL CAPITAL (thesis, Table 5 and Figure 6)
# Same design as Part B. Unlike the Pareto distribution, Student-t has a centre and a
# left tail, like financial data. If the order of the measures is the same, it does not
# depend on the chosen family but on the heaviness of the tail.

def student_setting(setting):
    """One setting (n, nu, tau): the same results as pareto_setting."""
    n, nu, tau = setting
    rng = np.random.default_rng([int(nu * 10), n, int(tau * 1000), 7])
    C = t_es(tau, nu)
    levels = {m: t_level(m, C, nu) for m in MEASURES}
    widths = true_widths(rng, n, C, levels, student_draw(nu))
    return [dict(nu=nu, n=n, level=tau, capital=C, measure=m, param=levels[m],
                 true_rel_width=widths[m], obs_above=n * student_t.sf(C, nu))
            for m in MEASURES]


def part_c():
    """Computes (or loads) all Student-t settings and prints the widths."""
    heading(f"PART C - STUDENT-t LOSSES AT EQUAL CAPITAL, R = {R} (Table 5, Figure 6)")
    res = run_missing("sim_student.csv", ["n", "nu", "level"],
                      [(n, nu, tau) for n in NS for nu in STUDENT_NUS for tau in LEVELS],
                      student_setting)
    print_widths(res, "nu")


# PART D - VaR INTERVAL WITH TWO DENSITY ESTIMATES (thesis, Tables 6 and 7)
# The variance of the VaR estimator, p(1-p) / f(q)^2, needs the density f at the
# quantile q. The coverage of the 95% interval is measured with two choices:
#   paper rule      kernel estimate whose window holds at least 10% of the losses
#   Hall-Sheather   slope of the empirical quantile function (used in the thesis)

def var_density_setting(setting):
    """One setting (n, a, tau): coverage of the VaR interval with both density estimates."""
    n, a, tau = setting
    rng = np.random.default_rng([int(a * 10), n, int(tau * 1000), 11])
    C = pareto_es(tau, a)
    p = pareto_level("VaR", C, a)
    hits = {"paper rule": 0, "Hall-Sheather": 0}
    for xs in sorted_samples(rng, n, R, pareto_draw(a)):
        q = var_estimate(xs, p)
        standard_errors = {"paper rule": np.sqrt(p * (1 - p) / n) / density_paper_rule(xs, q),
                           "Hall-Sheather": var_se_hall_sheather(xs, p)}
        for method, se in standard_errors.items():
            hits[method] += abs(q - C) <= Z95 * se
    return [dict(alpha=a, n=n, level=tau, density=method, coverage=h / R)
            for method, h in hits.items()]


def part_d():
    """Prints the coverage by density estimate, tail index, capital level and sample size."""
    heading(f"PART D - COVERAGE OF THE VaR INTERVAL BY DENSITY ESTIMATE, R = {R} (Tables 6, 7)")
    res = run_missing("sim_var_bandwidth.csv", ["n", "alpha", "level"],
                      [(n, a, tau) for n in VAR_NS for a in ALPHAS for tau in VAR_LEVELS],
                      var_density_setting)
    for method in ("paper rule", "Hall-Sheather"):
        table = res[res.density == method].pivot(index=["alpha", "level"], columns="n",
                                                 values="coverage")
        print(f"\n{method}: coverage of the 95% interval by sample size n")
        print(table.map(lambda v: f"{v:.1%}").to_string())


# PART E - COVERAGE OF THE ASYMPTOTIC INTERVALS (thesis, Table 17)

def coverage_setting(setting):
    """One setting (a, n, tau): share of the asymptotic 95% intervals of every measure that
    contain the true capital (VaR: Hall-Sheather)."""
    a, n, tau = setting
    rng = np.random.default_rng([int(a * 10), n, int(tau * 1000), 21])
    C = pareto_es(tau, a)
    levels = {m: pareto_level(m, C, a) for m in MEASURES}
    hits = {m: 0 for m in MEASURES}
    for xs in sorted_samples(rng, n, R, pareto_draw(a)):
        for m in MEASURES:
            est, se = estimate_and_se(m, xs, levels[m])
            hits[m] += abs(est - C) <= Z95 * se
    return [dict(alpha=a, n=n, level=tau, measure=m, coverage=hits[m] / R) for m in MEASURES]


def part_e():
    """Prints the coverage of the intervals of all four measures."""
    heading(f"PART E - COVERAGE OF THE ASYMPTOTIC 95% INTERVALS, R = {R} (Table 17)")
    res = run_missing("sim_coverage.csv", ["alpha", "n", "level"],
                      [(a, n, tau) for a in COVERAGE_ALPHAS for n in NS
                       for tau in COVERAGE_LEVELS], coverage_setting)
    table = res.pivot(index=["level", "alpha", "n"], columns="measure", values="coverage")
    print(table[MEASURES].map(lambda v: f"{v:.0%}").to_string())


# CHECK THAT THE SAVED RESULTS CAN BE REPRODUCED (python simulation.py --verify)

def verify():
    """Recomputes a few settings of every part and compares them with the saved files."""
    heading("VERIFY - recomputed settings against the saved files")
    checks = [("A", "sim_dz_table1.csv", ["n", "nu", "p"], dz_setting,
               [(300, 2.5, 0.99), (1000, 5.0, 0.90)]),
              ("B", "sim_grid.csv", ["n", "alpha", "level"], pareto_setting,
               [(200, 4.0, 0.90), (200, 2.0, 0.99), (1000, 3.0, 0.95)]),
              ("C", "sim_student.csv", ["n", "nu", "level"], student_setting,
               [(200, 4.0, 0.975), (1000, 3.0, 0.90)]),
              ("D", "sim_var_bandwidth.csv", ["n", "alpha", "level"], var_density_setting,
               [(200, 3.0, 0.90), (1000, 2.2, 0.95)]),
              ("E", "sim_coverage.csv", ["alpha", "n", "level"], coverage_setting,
               [(4.0, 200, 0.90)])]
    all_equal = True
    for part, file, keys, worker, settings in checks:
        saved = pd.read_csv(HERE / file)
        with ProcessPoolExecutor(WORKERS) as pool:
            results = list(pool.map(worker, settings))
        for setting, rows in zip(settings, results):
            new = pd.DataFrame(rows).select_dtypes("number")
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
    """Runs Parts A to E in order."""
    part_a()
    part_b()
    part_c()
    part_d()
    part_e()


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify()
    else:
        with log_to(HERE / "simulation_output.txt"):
            main()
