"""
CHECKS: numbers quoted in the text of the thesis that no table shows
====================================================================
The other scripts produce the tables and figures. This script computes the remaining
numbers that appear only in sentences, so that every number in the thesis can be
traced to code. Each block says where in the thesis the number is used.

  A  Counts over the whole simulation (e.g. "72 reliable settings")   Section 6.2
  B  Expectile width compared with ES width                           Table 10
  C  S&P 500: ES against VaR and the extremile over all 39 levels     Section 7.5
  D  Limit of the VaR coverage and distance to the simulation         Section 6.3
  E  GARCH model: standard errors, half-life, constant mean           Appendix 3
  F  Tail index of the residuals before and after 2013                Chapter 8
  G  Results without the COVID period                                 (extra check)

Run last: needs the results of storm_analysis.py, financial_analysis.py, simulation.py
and var_coverage_limit.py. Output: 2. results/checks/checks_output.txt
Run time: a few seconds.
"""

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

from financial_analysis import REPORT_LEVELS, fit_garch, load_losses, relative_width
from output_tools import (RESIDUALS_CSV, RESULTS, SIMULATION, SP500_CSV, SP500_CSV_2024, banner,
                          log_to)
from risk_measures import MEASURES, MIN_TAIL_OBS, estimate, hill, match_level

OUT = RESULTS / "checks"
TIE = 1.05                                   # widths with a ratio below 1.05 count as equal
COVID = ("2020-02-19", "2020-06-30")         # crash and rebound, removed in block G


def load_simulation():
    """True relative widths of all simulated settings, one row per setting and one
    column per measure, plus the expected number of losses above the capital."""
    pareto = pd.read_csv(SIMULATION / "sim_grid.csv").rename(columns={"alpha": "tail_index"})
    student = pd.read_csv(SIMULATION / "sim_student.csv").rename(columns={"nu": "tail_index"})
    both = pd.concat([pareto.assign(family="Pareto"), student.assign(family="Student-t")])
    setting = ["family", "tail_index", "n", "level"]
    widths = both.pivot(index=setting, columns="measure", values="true_rel_width")[MEASURES]
    return widths.assign(obs_above=both.groupby(setting).obs_above.first()).reset_index()


def value_range(x):
    """Smallest and largest value as text."""
    return f"{x.min():.2f} to {x.max():.2f}"


def block_a(sim):
    """How often each measure is the most precise, counted over the reliable settings (at
    least 10 losses expected above the capital)."""
    banner("A  SIMULATION: COUNTS OVER ALL SETTINGS (Section 6.2)")
    ok = sim[sim.obs_above >= MIN_TAIL_OBS]
    print(f"settings: {len(sim)} in total, {len(ok)} reliable "
          f"({(ok.family == 'Pareto').sum()} Pareto, {(ok.family == 'Student-t').sum()} Student-t)")
    heavy, light = ok[ok.tail_index <= 3], ok[ok.tail_index >= 4]
    print(f"tail index <= 3: VaR is best or within 5% of the best in "
          f"{(heavy.VaR / heavy[MEASURES].min(axis=1) < TIE).sum()} of {len(heavy)} settings")
    print(f"tail index >= 4: ES is best in "
          f"{(light.ES == light[MEASURES].min(axis=1)).sum()} of {len(light)} settings")
    four = ok[ok.tail_index == 4]
    print(f"tail index = 4: the advantage of ES over VaR is below 5% in "
          f"{(four.VaR / four.ES < TIE).sum()} of {len(four)} settings")
    print(f"expectile interval narrower than the ES interval: "
          f"{(sim.Expectile < sim.ES).sum()} of {len(sim)} settings")


def block_b(sim):
    """Smallest and largest ratio of the expectile width to the ES width in each part of the
    thesis (last column of Table 10). Above 1 the expectile is less precise than ES."""
    banner("B  WIDTH OF THE EXPECTILE / WIDTH OF ES (Table 10)")
    storms = pd.read_csv(RESULTS / "storms" / "capital_sweep.csv")
    storms = storms[storms.reliable].pivot(index="level", columns="measure",
                                           values="rel_width_boot")
    sp500 = pd.read_csv(RESULTS / "sp500" / "fin_sweep.csv").pivot(
        index="level", columns="measure", values="rel_width_formula")
    big = sim[sim.n == 5000]
    heavy, light = big[big.tail_index.between(2.5, 3)], big[big.tail_index >= 4]
    for label, d in (("storms (bootstrap)", storms),
                     ("simulation, n = 5000, tail index 2.5-3", heavy),
                     ("simulation, n = 5000, tail index 4-6", light),
                     ("S&P 500 residuals (formula)", sp500)):
        print(f"{label:<42}{value_range(d.Expectile / d.ES)}")


def block_c():
    """Compares ES with the best measure over all 39 capital values of the S&P 500 analysis."""
    banner("C  S&P 500 RESIDUALS, ALL 39 CAPITAL LEVELS (Section 7.5)")
    sweep = pd.read_csv(RESULTS / "sp500" / "fin_sweep.csv")
    formula = sweep.pivot(index="level", columns="measure", values="rel_width_formula")
    boot = sweep.pivot(index="level", columns="measure", values="rel_width_boot")
    print(f"formula:   ES is at most {(formula.ES / formula.min(axis=1)).max() - 1:.1%} wider than "
          f"the best measure; largest difference ES - extremile "
          f"{(formula.ES - formula.Extremile).abs().max() * 100:.1f} percentage points")
    print(f"bootstrap: VaR is narrower than ES at {(boot.VaR < boot.ES).sum()} of {len(boot)} "
          "levels")
    print(f"smallest number of residuals above the capital: {sweep.obs_above.min()}")


def block_d():
    """Summarises Table 7: range of the limits of Theorem 4.1, how many times the density is
    overestimated, and the largest distance between the limit and the simulation."""
    banner("D  VaR INTERVAL WITH THE PAPER'S DENSITY RULE (Section 6.3, Table 7)")
    t = pd.read_csv(SIMULATION / "var_coverage_limit.csv")
    simulated = t[[c for c in t.columns if c.startswith("n=")]]
    diff = simulated.sub(t["limit"], axis=0).abs()
    print(f"limit of the coverage (Theorem 4.1): {t['limit'].min():.0%} to "
          f"{t['limit'].max():.0%}; "
          f"simulated coverage: {simulated.min().min():.0%} to {simulated.max().max():.0%}")
    print(f"the density is overestimated {(1 / t.f_ratio).min():.1f} to "
          f"{(1 / t.f_ratio).max():.1f} times")
    print(f"largest |simulation - limit|: {diff.max().max() * 100:.1f} percentage points, "
          f"for n = 20000: {diff['n=20000'].max() * 100:.1f}")


def block_e(loss):
    """GARCH model: robust against classical standard errors, half-life of a volatility shock
    ln(0.5) / ln(alpha_1 + beta_1), and the residuals of a model without the AR(1) term."""
    banner("E  GARCH MODEL (Appendix 3)")
    for dist, label in (("t", "Student-t"), ("normal", "normal")):
        robust = fit_garch(loss, dist=dist).std_err
        classical = fit_garch(loss, dist=dist, robust=False).std_err
        print(f"{label} innovations: robust and classical standard errors differ by at most "
              f"{(robust / classical - 1).abs().max():.0%}")
    for csv, label in ((SP500_CSV_2024, "data to Dec 2024"), (SP500_CSV, "data to Sep 2026")):
        par = fit_garch(load_losses(csv)).params
        persistence = par["alpha[1]"] + par["beta[1]"]
        print(f"{label}: alpha_1 + beta_1 = {persistence:.4f}, half-life of a volatility shock "
              f"{np.log(0.5) / np.log(persistence):.0f} days")
    z = fit_garch(loss, mean="Constant").std_resid
    p = acorr_ljungbox(z, lags=[10, 20], return_df=True).lb_pvalue
    print(f"constant mean instead of AR(1): Ljung-Box p-values of the residuals "
          f"{p.iloc[0]:.2f} (10 lags) and {p.iloc[1]:.2f} (20 lags)")


def block_f(z):
    """Is the tail of the residuals equally heavy in the first and the second half of the data?"""
    banner("F  TAIL INDEX OF THE RESIDUALS BY PERIOD, HILL ESTIMATE WITH k = 100 (Chapter 8)")
    for first, last in (("2000", "2012"), ("2013", "2026")):
        part = z[first:last]
        print(f"{first}-{last}: n = {len(part)}, tail index {hill(np.sort(part), 100):.1f}")


def block_g(z):
    """Repeats the comparison at equal capital without the days of the COVID crash."""
    banner(f"G  WIDTHS WITHOUT THE COVID PERIOD, {COVID[0]} to {COVID[1]} (extra check)")
    rows = []
    without = z.drop(z[COVID[0]:COVID[1]].index)
    for label, series in (("full sample", z), ("without COVID", without)):
        xs = np.sort(series)
        for tau in REPORT_LEVELS:
            C = estimate("ES", xs, tau)
            for m in MEASURES:
                level = tau if m == "ES" else match_level(m, xs, C)
                rows.append((label, tau, m, 100 * relative_width(m, xs, level, C)))
    table = pd.DataFrame(rows, columns=["sample", "level", "measure", "width"]).pivot(
        index="level", columns=["sample", "measure"], values="width")
    print("relative width of the asymptotic interval, %:")
    print(table.round(1).to_string())
    change = (table["without COVID"] - table["full sample"]).abs().max().max()
    print(f"largest change: {change:.2f} percentage points")


def main():
    """Loads the saved results and prints all blocks."""
    sim = load_simulation()
    loss = load_losses()
    z = pd.read_csv(RESIDUALS_CSV, parse_dates=["date"], index_col="date")["z"]
    block_a(sim)
    block_b(sim)
    block_c()
    block_d()
    block_e(loss)
    block_f(z)
    block_g(z)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with log_to(OUT / "checks_output.txt"):
        main()
