"""
SEVERE STORMS (thesis, Chapter 5 and Appendix 1)
================================================
Question: how precisely can the four risk measures be estimated from 203 storm
losses when all four require the same capital?

Data: NOAA billion-dollar disasters, 0. data/events-US-1980-2024-Q4.csv. One
observation = the loss of one severe storm, in billions of 2024 dollars.

The script runs, in this order:                                     thesis
  PART 1  Replication of Debrauwer, Gijbels & Herrmann (2025)       Table 11
          (their Tables 6-8), as a check of the estimators
  PART 2  Are the assumptions of the theory acceptable?             Section 5.2,
          (KPSS, Ljung-Box, Mann-Kendall and Levene tests)          Tables 12, 13
  PART 3  Same level: why it is not a fair comparison               Section 3.3
  PART 4  Equal capital: width of the 95% interval of each          Section 5.3,
          measure, by the asymptotic formula and by the bootstrap   Table 4, Fig. 2
  PART 5  The level each measure needs to reach the same capital    Table 3
  PART 6  Test of all formulas on simulated data with known truth   (check only)

Output (2. results/storms):
  storm_output.txt             everything printed by this script
  capital_sweep.csv            all results of Part 4
  matched_parameters.csv/.tex  Part 5
  sweep_bootstrap              Figure 2 of the thesis
  sweep_formula, weight_shapes additional figures, not in the thesis

Run time: about 1 minute, most of it the bootstrap in Part 4.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import gaussian_kde, kendalltau, levene, norm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import kpss

from output_tools import (LOOK, RESULTS, STORM_CSV, VU_BURGUNDY, VU_DARK_GREY, VU_LIGHT_GREY,
                          VU_PINK, apply_style, banner, figure_title, log_to, save_figure)
from risk_measures import (MEASURES, WEIGHT, Z95, estimate, estimate_and_se, expectile_se,
                           is_reliable, match_level, observations_above, positions,
                           var_se_paper_rule, weight_es, weight_extremile, weighted_mean,
                           weighted_sum_se)

OUT = RESULTS / "storms"
CPI_2023, CPI_2024 = 304.702, 313.689      # US consumer price index (CPI-U), annual averages
B = 5000                                   # bootstrap resamples
SWEEP_LEVELS = np.round(np.arange(0.50, 0.971, 0.01), 2)      # ES levels that define the capital
DOLLARS = "$bn, 2024"


# ===========================================================================
# DATA
# ===========================================================================
def load_events(last_year, dollars):
    """All NOAA events up to `last_year`; column "cost" in billions of 2023 or
    2024 dollars. The file itself is in millions of 2024 dollars."""
    df = pd.read_csv(STORM_CSV, skiprows=2)                    # two title lines on top
    df["year"] = df["Begin Date"] // 10000                     # dates look like 19800410
    df = df[df["year"] <= last_year].copy()
    factor = 1.0 if dollars == 2024 else CPI_2024 / CPI_2023
    df["cost"] = df["CPI-Adjusted Cost"] / factor / 1000       # millions -> billions
    return df


def severe_storms(df):
    """Losses of the severe storms, sorted from smallest to largest."""
    return np.sort(df.loc[df["Disaster"] == "Severe Storm", "cost"].to_numpy())


# ===========================================================================
# PART 1 - REPLICATION OF THE PAPER (thesis, Table 11)
# The paper used an earlier version of the NOAA archive (1980-2023, 2023 dollars),
# so the counts and values agree closely but not exactly.
# ===========================================================================
# published values: event type -> (number of events, total cost in $bn)
PAPER_TABLE6 = {"Drought": (30, 334.8), "Flooding": (41, 190.2), "Freeze": (9, 36.0),
                "Severe Storm": (177, 423.1), "Tropical Cyclone": (60, 1359.0),
                "Wildfire": (21, 135.5), "Winter Storm": (22, 97.1)}
PAPER_ES = {0.85: 5.73, 0.95: 9.21}
PAPER_CI = {("ES", 0.85): (4.35, 7.12), ("ES", 0.95): (6.04, 12.37),
            ("Q25", 0.85): (3.39, 4.55), ("Q25", 0.95): (4.51, 6.97)}


def es_exact_area(xs, tau):
    """The paper's estimator e^L of ES: the weight of X_(i) is the exact increase
    of the distortion function D(u) = max(0, (u - tau)/(1 - tau)) over
    ((i-1)/(n+1), i/(n+1))."""
    def D(u):
        return np.clip((u - tau) / (1.0 - tau), 0.0, 1.0)
    n1 = len(xs) + 1
    i = np.arange(1, n1)
    return np.sum((D(i / n1) - D((i - 1) / n1)) * xs)


def es_plain_average(xs, tau):
    """The paper's estimator e^LM of ES: (1/n) sum d(u_i) X_(i), without dividing
    by the average weight (weighted_mean() is the paper's e^M)."""
    return np.mean(weight_es(positions(len(xs)), tau) * xs)


def quantile_interval_paper(xs, p):
    """Quantile X_(ceil(p(n+1))) and its 95% interval as in the paper's Table 8.
    The density comes from scipy's kernel estimate (Scott's bandwidth)."""
    n = len(xs)
    q = xs[min(max(int(np.ceil(p * (n + 1))), 1), n) - 1]
    se = np.sqrt(p * (1 - p) / n) / gaussian_kde(xs)(q)[0]
    return q, q - Z95 * se, q + Z95 * se


def part1_replication(df, xs):
    """Compares our values with the published Tables 6-8 of the paper. Small differences come
    from later revisions of the NOAA data. df = all events, xs = sorted storm losses."""
    banner("PART 1 - REPLICATION, paper's Table 6 (1980-2023, billions of 2023 USD)")
    print(f"{'Type':<18}{'n (ours)':>10}{'n (paper)':>11}{'$bn (ours)':>13}{'$bn (paper)':>13}")
    for kind, (n_paper, cost_paper) in PAPER_TABLE6.items():
        sub = df[df["Disaster"] == kind]
        print(f"{kind:<18}{len(sub):>10}{n_paper:>11}{sub['cost'].sum():>13.1f}{cost_paper:>13.1f}")
    print(f"{'All':<18}{len(df):>10}{360:>11}{df['cost'].sum():>13.1f}{2575.7:>13.1f}")
    print("The final NOAA archive contains events added or revised after the paper's\n"
          "snapshot, so the counts are slightly higher.")

    banner(f"PART 1 - REPLICATION, paper's Table 7: ES of severe storms (n = {len(xs)})")
    print(f"{'tau':>6}{'e^L':>9}{'e^LM':>9}{'e^M':>9}{'paper':>9}")
    for tau in (0.85, 0.95):
        print(f"{tau:>6}{es_exact_area(xs, tau):>9.2f}{es_plain_average(xs, tau):>9.2f}"
              f"{weighted_mean(xs, weight_es, tau):>9.2f}{PAPER_ES[tau]:>9.2f}")

    banner("PART 1 - REPLICATION, paper's Table 8: 95% intervals")
    print(f"{'measure':<9}{'tau':>6}{'est':>8}{'interval (ours)':>18}{'interval (paper)':>18}"
          f"{'rel. width':>12}")
    for tau in (0.85, 0.95):
        es, se = es_plain_average(xs, tau), weighted_sum_se(xs, weight_es, tau)
        rows = {"ES": (es, es - Z95 * se, es + Z95 * se),
                # the 0.25-quantile of the losses above the tau-quantile is the
                # quantile of X at the level tau + 0.25 (1 - tau)
                "Q25": quantile_interval_paper(xs, tau + 0.25 * (1 - tau))}
        for name, (est, lo, hi) in rows.items():
            plo, phi = PAPER_CI[(name, tau)]
            print(f"{name:<9}{tau:>6}{est:>8.2f}{f'[{lo:.2f}, {hi:.2f}]':>18}"
                  f"{f'[{plo:.2f}, {phi:.2f}]':>18}{(hi - lo) / est:>11.0%}")


# ===========================================================================
# PART 2 - ARE STORM LOSSES I.I.D. OVER TIME? (thesis, Section 5.2)
# The theory assumes independent, identically distributed losses. Storms happen
# one after another, and the climate warmed over 1980-2024, so the losses in TIME
# order are tested:
#   stationarity          KPSS test          H0: stationary around a constant level
#   independence          Ljung-Box test     H0: no autocorrelation up to the lag
#   same level            Mann-Kendall test  H0: no monotone trend
#   same spread           Levene test        H0: equal spread in all decades
# A p-value above 0.05 means that H0 is not rejected. (The NUMBER of storms per
# year clearly grows. That does not matter here: the analysis is about the loss
# of one storm.)
# ===========================================================================
def mann_kendall(x):
    """Mann-Kendall trend test for x in time order.
    S = (pairs where the later value is larger) - (pairs where it is smaller).
    Without a trend, (S - sign(S)) / sqrt(Var S) is approximately N(0, 1).
    Returns Kendall's tau, the Z statistic and the two-sided p-value."""
    n = len(x)
    S = sum(np.sign(x[i + 1:] - x[i]).sum() for i in range(n - 1))
    _, ties = np.unique(x, return_counts=True)                 # sizes of groups of equal values
    var_S = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18
    Z = (S - np.sign(S)) / np.sqrt(var_S)                      # with continuity correction
    return S / (n * (n - 1) / 2), Z, 2 * norm.sf(abs(Z))


def part2_assumptions(df):
    """Tests the assumptions of Theorem 3.6 on the storm losses in time order: distinct values,
    stationarity, no autocorrelation, no trend, equal variance, and the losses by decade."""
    storms = df[df["Disaster"] == "Severe Storm"].sort_values("Begin Date")
    x = storms["cost"].to_numpy()                              # in time order, not sorted
    banner(f"PART 2 - ARE STORM LOSSES I.I.D. OVER TIME? (n = {len(x)})")
    print(f"continuity: {len(np.unique(x))} distinct values out of {len(x)}")

    # statsmodels reports KPSS p-values only between 0.01 and 0.10
    stat, p, lags, _ = kpss(x, regression="c", nlags="auto")
    print(f"KPSS (H0: stationary):            stat = {stat:.3f}, p = {p:.2f}"
          f"{' (i.e. p >= 0.10)' if p >= 0.10 else ''}, lags = {lags}")

    print("Ljung-Box (H0: no autocorrelation):")
    for lag, row in acorr_ljungbox(x, lags=[5, 10, 20], return_df=True).iterrows():
        print(f"  lag {lag:>2}: Q = {row['lb_stat']:.2f}, p = {row['lb_pvalue']:.2f}")

    tau, Z, p = mann_kendall(x)
    print(f"Mann-Kendall (H0: no trend):      tau = {tau:.3f}, Z = {Z:.2f}, p = {p:.2f}")
    scipy_test = kendalltau(np.arange(len(x)), x)
    print(f"  check with scipy.stats.kendalltau: tau = {scipy_test.statistic:.3f}, "
          f"p = {scipy_test.pvalue:.2f}")

    # logarithms, because the losses are heavy-tailed; center="median" makes the
    # test robust (Brown-Forsythe version)
    decade = (storms["year"] // 10 * 10).to_numpy()
    test = levene(*[np.log(x[decade == d]) for d in np.unique(decade)], center="median")
    print(f"Levene (H0: equal spread of the log loss across decades): "
          f"W = {test.statistic:.2f}, p = {test.pvalue:.2f}")

    by_decade = storms.groupby(storms["year"] // 10 * 10)["cost"]
    table = pd.DataFrame({"count": by_decade.size(), "median": by_decade.median(),
                          "q90": by_decade.quantile(0.90)})
    table.index.name = "decade"
    print(f"\nStorms per decade, median and 90% quantile of the loss ({DOLLARS}); "
          "2020 = 2020-2024 only:")
    print(table.round(2).to_string())


# ===========================================================================
# PART 3 - SAME LEVEL (thesis, Section 3.3)
# At the same level the four measures require very different capital, so a
# comparison of their precision would mix precision with conservatism.
# ===========================================================================
def part3_same_level(xs):
    """Prints the capital of the four measures at the same level. The amounts differ, so their
    interval widths at the same level are not comparable."""
    banner("PART 3 - THE FOUR MEASURES AT THE SAME LEVEL (capital differs)")
    print(f"{'level':>6}{'measure':>12}{'capital':>10}{'losses above':>14}")
    for level in (0.85, 0.95):
        for name in MEASURES:
            value = estimate(name, xs, level)
            print(f"{level:>6}{name:>12}{value:>10.2f}{observations_above(xs, value):>14}")
    top = xs[::-1]
    print(f"\nBasel level on 203 storms: VaR-99 = {estimate('VaR', xs, 0.99):.2f}, while the three "
          f"largest storms are {top[0]:.2f}, {top[1]:.2f}, {top[2]:.2f}:\n"
          "VaR-99 is almost the second largest storm, so this sample is too small for it.")


# ===========================================================================
# PART 4 - EQUAL CAPITAL (thesis, Section 5.3)
# The capital C runs through ES_0.50, ES_0.51, ..., ES_0.97. For every C each
# measure is set to the level at which it equals C, and the RELATIVE WIDTH
#     (upper end - lower end of the 95% interval) / C
# is computed in two ways. A smaller width means a more precise estimate.
# ===========================================================================
def part4_equal_capital(xs):
    """Main result for the storms: interval width of every measure at each capital, by the
    asymptotic formula and by the bootstrap. Returns all results as a table."""
    n = len(xs)

    # --- a) asymptotic formula, width = 2 * 1.96 * s.e. / C. For VaR this uses the
    #        paper's density rule, to show how narrow that interval is on these data
    rows = []
    for tau in SWEEP_LEVELS:
        C = estimate("ES", xs, tau)
        for name in MEASURES:
            level = tau if name == "ES" else match_level(name, xs, C)
            _, se = estimate_and_se(name, xs, level, var_se=var_se_paper_rule)
            rows.append(dict(level=tau, capital=C, measure=name, param=level,
                             rel_width=2 * Z95 * se / C, reliable=is_reliable(xs, C),
                             obs_above=observations_above(xs, C)))
    res = pd.DataFrame(rows)

    # --- b) percentile bootstrap: draw n storms with replacement, re-estimate, repeat
    #        B times; the interval is the middle 95% of the B estimates. The same
    #        resamples are used for every measure and capital; the levels stay fixed.
    resamples = np.random.default_rng(7).integers(0, n, size=(B, n))
    samples = np.sort(xs[resamples], axis=1)
    widths = []
    for _, row in res.iterrows():
        estimates = [estimate(row["measure"], s, row["param"]) for s in samples]
        lo, hi = np.percentile(estimates, [2.5, 97.5])
        widths.append((hi - lo) / row["capital"])
    res["rel_width_boot"] = widths
    res["ratio"] = res["rel_width"] / res["rel_width_boot"]
    res.to_csv(OUT / "capital_sweep.csv", index=False)

    # --- printed summary at selected levels
    show = res[res["level"].isin([0.50, 0.60, 0.70, 0.80, 0.82, 0.85, 0.90, 0.95])].copy()
    mark = np.where(show["reliable"], "", "*")
    show["bootstrap"] = [f"{w:.0%}{m}" for w, m in zip(show["rel_width_boot"], mark)]
    show["formula"] = [f"{w:.0%} ({r:.2f}){m}" for w, r, m in
                       zip(show["rel_width"], show["ratio"], mark)]
    for column, text in (("bootstrap", f"bootstrap, B = {B} (thesis, Table 4)"),
                         ("formula", "asymptotic formula (in brackets: formula / bootstrap)")):
        banner(f"PART 4 - RELATIVE WIDTH AT EQUAL CAPITAL: {text}")
        table = show.pivot(index="level", columns="measure", values=column)[MEASURES]
        table.insert(0, "storms above C", show.groupby("level")["obs_above"].first())
        table.insert(0, "capital", show.groupby("level")["capital"].first().round(2))
        print(table.to_string())
        print("* = fewer than 10 storms above the capital: not used (thesis, Section 3.6)")
    print("ratio < 1 for VaR: the density rule of the paper makes the interval too narrow")
    return res


# ===========================================================================
# PART 5 - LEVELS THAT GIVE THE SAME CAPITAL (thesis, Table 3 uses the row 0.80)
# ===========================================================================
def part5_matched_levels(res):
    """Table of the levels at which the four measures give the same capital."""
    selected = res[res["level"].isin([0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95])]
    table = selected.pivot(index="level", columns="measure", values="param")[MEASURES]
    table.insert(0, "capital", selected.groupby("level")["capital"].first())
    table.to_csv(OUT / "matched_parameters.csv")
    banner("PART 5 - THE LEVEL OF EACH MEASURE AT THE SAME CAPITAL")
    print(table.round(3).to_string())

    lines = [r"\begin{tabular}{rr" + "r" * len(MEASURES) + "}", r"\hline",
             r"ES level & Capital (\$bn, 2024) & " + " & ".join(MEASURES) + r" \\", r"\hline"]
    for level, row in table.iterrows():
        cells = [f"{level:.2f}", f"{row['capital']:.2f}"] + [f"{row[m]:.3f}" for m in MEASURES]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    (OUT / "matched_parameters.tex").write_text("\n".join(lines) + "\n")


# ===========================================================================
# PART 6 - TEST OF THE FORMULAS ON SIMULATED DATA (check only)
# Samples are drawn from a Pareto distribution, where the true value of every
# measure is known. Printed for each measure, at equal true capital:
#   bias               average estimate compared with the truth
#   true sd            real standard deviation of the estimates
#   formula (true F)   s.e. formula at the true distribution / true sd
#                      -> should be near 1: the formula is coded correctly
#   formula (sample)   s.e. computed from the sample, as on real data / true sd
#                      -> below 1: the interval is too narrow at this sample size
# For tail index 3 the estimates themselves are heavy-tailed, so their simulated
# standard deviation is noisy; tail index 4 is the cleaner test.
# ===========================================================================
TEST_SAMPLES, TEST_N, TEST_BIG = 2000, 200, 1_000_000


def pareto_quantile(u, a):
    """Quantile function of the Pareto distribution F(x) = 1 - x^(-a), x >= 1."""
    return (1 - u) ** (-1 / a)


def pareto_level(name, C, a):
    """Level at which the TRUE value of the measure equals C for Pareto(a)."""
    if name == "VaR":
        return 1 - C ** (-a)
    if name == "ES":
        return brentq(lambda t: a / (a - 1) * pareto_quantile(t, a) - C, 1e-6, 1 - 1e-9)
    if name == "Extremile":
        def extremile(t):
            return quad(lambda u: pareto_quantile(u, a) * weight_extremile(u, t),
                        0, 1, limit=400)[0]
        return brentq(lambda t: extremile(t) - C, 0.5, 0.9999)
    # expectile: solve its defining equation at the point C for the level delta
    excess = C ** (1 - a) / (a - 1)                            # E[(X - C)+]
    surplus = C - a / (a - 1) + excess                         # E[(C - X)+]
    return surplus / (excess + surplus)


def se_at_true_distribution(name, level, a, big):
    """Asymptotic s.e. for a sample of size TEST_N at the true distribution; the
    very large sample `big` stands in for the true distribution."""
    scale = np.sqrt(len(big) / TEST_N)
    if name == "VaR":
        density = a * pareto_quantile(level, a) ** (-a - 1)
        return np.sqrt(level * (1 - level) / TEST_N) / density
    if name == "Expectile":
        return expectile_se(big, level) * scale
    return weighted_sum_se(big, WEIGHT[name], level) * scale


def part6_test_on_simulated_data():
    """Checks the formulas on Pareto samples, where the true capital is known: the estimates
    should have a small bias, and the asymptotic standard error at the true distribution
    should be close to the real standard deviation (ratio near 1)."""
    rng = np.random.default_rng(123)
    banner(f"PART 6 - TEST ON SIMULATED PARETO DATA: n = {TEST_N}, {TEST_SAMPLES} samples")
    for a in (4.0, 3.0):
        big = np.sort(pareto_quantile(rng.random(TEST_BIG), a))
        for tau in (0.80, 0.90):
            C = a / (a - 1) * pareto_quantile(tau, a)          # true ES at tau
            samples = np.sort(pareto_quantile(rng.random((TEST_SAMPLES, TEST_N)), a), axis=1)
            print(f"\nPareto tail index a = {a}, capital = true ES-{tau:.2f} = {C:.3f}")
            print(f"{'measure':<11}{'level':>7}{'bias':>8}{'true sd':>9}"
                  f"{'formula(true F)':>17}{'formula(sample)':>17}")
            for name in MEASURES:
                level = pareto_level(name, C, a)
                pairs = np.array([estimate_and_se(name, s, level, var_se=var_se_paper_rule)
                                  for s in samples])
                est, se = pairs[:, 0], pairs[:, 1]
                sd = est.std()
                print(f"{name:<11}{level:>7.3f}{(est.mean() - C) / C:>8.1%}{sd:>9.3f}"
                      f"{se_at_true_distribution(name, level, a, big) / sd:>17.2f}"
                      f"{se.mean() / sd:>17.2f}")
    print("\nVaR uses the paper's density rule here: its interval is far too narrow.")


# ===========================================================================
# FIGURES
# ===========================================================================
# possible tick values on the upper axis (the measure's own level)
OWN_TICKS = {"VaR": [0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99],
             "ES": [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97],
             "Extremile": [0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99],
             "Expectile": [0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99]}
OWN_LABEL = {"VaR": "VaR level p at this capital",
             "ES": "ES level τ at this capital",
             "Extremile": "Extremile level τ' at this capital",
             "Expectile": "Expectile level δ at this capital"}


def spread_ticks(candidates, capital, level, min_gap):
    """Candidate levels inside the plotted range that are at least `min_gap`
    apart on the capital axis, so that the tick labels do not overlap."""
    chosen, last = [], -np.inf
    for t in candidates:
        if level.min() <= t <= level.max():
            c = np.interp(t, level, capital)
            if c - last >= min_gap:
                chosen.append(t)
                last = c
    return chosen


def reliable_part(s, col):
    """Capital and width, with gaps where the result is not reliable."""
    ok = s["reliable"].astype(bool)
    return s["capital"].where(ok), s[col].where(ok), ok


def figure_sweep_panels(res, col, fname, ylabel, title):
    """One panel per measure (coloured; the other measures in grey), one panel with
    all four, and a panel that explains how to read the figure.
      lower axis   capital, the same for every measure
      upper axis   the level this measure needs to reach that capital
      col          "rel_width_boot" (bootstrap) or "rel_width" (formula)"""
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))
    axes = axes.ravel()
    for ax in axes[1:5]:
        ax.sharex(axes[0])
        ax.sharey(axes[0])
    xmin = res["capital"].min()
    xmax = res.loc[res["reliable"].astype(bool), "capital"].max() * 1.04    # reliable part only

    for ax, name in zip(axes, MEASURES):
        for k, other in enumerate(m for m in MEASURES if m != name):
            xs, ys, _ = reliable_part(res[res["measure"] == other], col)
            ax.plot(xs, ys, color=VU_LIGHT_GREY, lw=1.6, zorder=1,
                    label="other measures" if k == 0 else None)
        s = res[res["measure"] == name]
        look = LOOK[name]
        xs, ys, ok = reliable_part(s, col)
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

        # top axis: this measure's own level at the given capital
        valid = s.dropna(subset=["param"]).sort_values("capital")
        cap_v, par_v = valid["capital"].to_numpy(), valid["param"].to_numpy()
        top = ax.secondary_xaxis("top", functions=(
            lambda c, cv=cap_v, pv=par_v: np.interp(c, cv, pv),
            lambda p, cv=cap_v, pv=par_v: np.interp(p, pv, cv)))
        ticks = spread_ticks(OWN_TICKS[name], cap_v, par_v, min_gap=0.55)
        top.set_xticks(ticks)
        top.set_xticklabels([f"{t:g}" for t in ticks], fontsize=9, color=look["color"])
        top.set_xlabel(OWN_LABEL[name], fontsize=9, color=look["color"])
        ax.spines["top"].set_visible(True)

    ax = axes[4]                                       # panel 5: all together
    for name in MEASURES:
        xs, ys, _ = reliable_part(res[res["measure"] == name], col)
        look = LOOK[name]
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
    figure_title(fig, title)
    fig.tight_layout()
    save_figure(fig, OUT, fname)


def figure_weight_shapes(xs):
    """The weights d(u) of ES and the extremile at the same capital, ES_0.85. VaR
    and the expectile have no such weight (d = 1), so they are not shown."""
    n = len(xs)
    last = n / (n + 1)                                         # position of the largest storm
    C = estimate("ES", xs, 0.85)
    p_ext = match_level("Extremile", xs, C)

    u = np.linspace(0.0005, 0.9995, 4000)
    curves = [(np.ones_like(u),       VU_DARK_GREY, ":",  1.5, "Mean (flat weight)"),
              (weight_es(u, 0.85),         VU_BURGUNDY,  "-",  2.4, "ES, τ = 0.85 (hard cut-off)"),
              (weight_extremile(u, p_ext), VU_PINK,      "--", 2.4,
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
    ax.set_title(f"Weight shapes at equal capital ({C:.2f} {DOLLARS}, severe storms)",
                 color=VU_BURGUNDY, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, OUT, "weight_shapes")


# ===========================================================================
# RUN EVERYTHING
# ===========================================================================
def main():
    """Runs all parts in order and draws the figures."""
    # the paper's window and dollars, only for the replication
    df_paper = load_events(last_year=2023, dollars=2023)
    part1_replication(df_paper, severe_storms(df_paper))

    # own analysis: the full archive 1980-2024 in 2024 dollars
    df = load_events(last_year=2024, dollars=2024)
    xs = severe_storms(df)
    banner(f"OWN ANALYSIS: severe storms 1980-2024, n = {len(xs)}, {DOLLARS}")
    print(f"mean {xs.mean():.2f}, median {np.median(xs):.2f}, largest {xs[-1]:.2f}")
    part2_assumptions(df)
    part3_same_level(xs)
    sweep = part4_equal_capital(xs)
    part5_matched_levels(sweep)
    part6_test_on_simulated_data()

    banner("FIGURES")
    apply_style(**{"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                   "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
                   "axes.edgecolor": VU_DARK_GREY, "grid.linewidth": 0.8,
                   "lines.linewidth": 2.2, "lines.markersize": 5})
    figure_sweep_panels(sweep, "rel_width_boot", "sweep_bootstrap",
                        "Relative width of 95% bootstrap CI",
                        f"Statistical price at equal capital - bootstrap "
                        f"(severe storms 1980-2024, n = {len(xs)})")
    figure_sweep_panels(sweep, "rel_width", "sweep_formula",
                        "Relative width of 95% CI (formula)",
                        f"Statistical price at equal capital - asymptotic formulas "
                        f"(severe storms 1980-2024, n = {len(xs)})")
    figure_weight_shapes(xs)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with log_to(OUT / "storm_output.txt"):
        main()
