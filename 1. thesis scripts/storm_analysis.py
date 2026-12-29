"""
SEVERE STORMS (thesis, Chapter 5 and Appendix 1)

Question: how precisely can the four risk measures be estimated from 203 storm
losses when all four require the same capital?

Data: NOAA billion-dollar disasters, 0. data/events-US-1980-2024-Q4.csv. One
observation = the loss of one severe storm, in billions of 2024 dollars.

The script runs, in this order:                                     thesis
  PART 1  Replication of Debrauwer, Gijbels & Herrmann (2025),      Table 11
          as a check of the estimators
  PART 2  Are the assumptions of the theory acceptable?             Section 5.2,
          (KPSS, Ljung-Box, Mann-Kendall and Levene tests)          Tables 12, 13
  PART 3  Equal capital: width of the 95% interval of each          Section 5.3,
          measure, by the bootstrap and by the asymptotic formula   Tables 3, 4, Figure 2

Output
  2. results/storms/storm_output.txt    everything printed by this script
  2. results/storms/capital_sweep.csv   all results of Part 3
  graphs_lt/sweep_bootstrap_lt.png      Figure 2

Run time: about 1 minute, most of it the bootstrap in Part 3.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, levene, norm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import kpss

from output_tools import (LOOK, NAME_LT, RESULTS, STORM_CSV, VU_DARK_GREY, VU_LIGHT_GREY,
                          apply_style, figure_title, heading, log_to, lt_number, lt_short,
                          save_figure)
from risk_measures import (MEASURES, Z95, estimate, estimate_and_se, is_reliable, match_level,
                           observations_above, positions, var_se_paper_rule, weight_es,
                           weighted_mean, weighted_sum_se)

OUT = RESULTS / "storms"
CPI_2023, CPI_2024 = 304.702, 313.689      # US consumer price index (CPI-U), annual averages
B = 5000                                   # bootstrap resamples
SWEEP_LEVELS = np.round(np.arange(0.50, 0.971, 0.01), 2)      # ES levels that define the capital


# DATA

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


# PART 1 - REPLICATION OF THE PAPER (thesis, Table 11)
# The paper used an earlier version of the NOAA archive (1980-2023, 2023 dollars),
# so the number of storms and the values agree closely but not exactly.

# published values for severe storms, by the level tau
PAPER_ES = {0.85: 5.73, 0.95: 9.21}
PAPER_CI = {("ES", 0.85): (4.35, 7.12), ("ES", 0.95): (6.04, 12.37),
            ("Q25", 0.85): (3.39, 4.55), ("Q25", 0.95): (4.51, 6.97)}


def es_plain_average(xs, tau):
    """The estimator of ES that belongs to the paper's intervals: (1/n) sum d(u_i) X_(i),
    without dividing by the average weight (weighted_mean() is the paper's e^M)."""
    return np.mean(weight_es(positions(len(xs)), tau) * xs)


def quantile_interval_paper(xs, p):
    """95% interval of the quantile X_(ceil(p(n+1))) as in the paper's Table 8.
    The density comes from scipy's kernel estimate (Scott's bandwidth)."""
    n = len(xs)
    q = xs[min(max(int(np.ceil(p * (n + 1))), 1), n) - 1]
    se = np.sqrt(p * (1 - p) / n) / gaussian_kde(xs)(q)[0]
    return q - Z95 * se, q + Z95 * se


def part1_replication(xs):
    """Compares our values with the published ones. xs = sorted losses of the severe storms."""
    heading(f"PART 1 - REPLICATION OF THE PAPER, severe storms 1980-2023, $bn, 2023 (Table 11)\n"
            f"number of storms: {len(xs)} here, 177 in the paper")
    for tau in (0.85, 0.95):
        print(f"ES at tau = {tau}: {weighted_mean(xs, weight_es, tau):.2f} "
              f"(paper {PAPER_ES[tau]:.2f})")
    print(f"\n{'95% interval':<14}{'tau':>6}{'here':>18}{'paper':>18}")
    for tau in (0.85, 0.95):
        es, se = es_plain_average(xs, tau), weighted_sum_se(xs, weight_es, tau)
        rows = {"ES": (es - Z95 * se, es + Z95 * se),
                # the 0.25-quantile of the losses above the tau-quantile is the
                # quantile of X at the level tau + 0.25 (1 - tau)
                "Q25": quantile_interval_paper(xs, tau + 0.25 * (1 - tau))}
        for name, (lo, hi) in rows.items():
            plo, phi = PAPER_CI[(name, tau)]
            print(f"{name:<14}{tau:>6}{f'[{lo:.2f}, {hi:.2f}]':>18}{f'[{plo:.2f}, {phi:.2f}]':>18}")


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

def mann_kendall(x):
    """Mann-Kendall trend test for x in time order.
    S = (pairs where the later value is larger) - (pairs where it is smaller).
    Without a trend, (S - sign(S)) / sqrt(Var S) is approximately N(0, 1).
    Returns the Z statistic and the two-sided p-value."""
    n = len(x)
    S = sum(np.sign(x[i + 1:] - x[i]).sum() for i in range(n - 1))
    _, ties = np.unique(x, return_counts=True)                 # sizes of groups of equal values
    var_S = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18
    Z = (S - np.sign(S)) / np.sqrt(var_S)                      # with continuity correction
    return Z, 2 * norm.sf(abs(Z))


def part2_assumptions(df):
    """Tests the assumptions of Theorem 3.6 on the storm losses in time order: distinct values,
    stationarity, no autocorrelation, no trend, equal variance, and the losses by decade."""
    storms = df[df["Disaster"] == "Severe Storm"].sort_values("Begin Date")
    x = storms["cost"].to_numpy()                              # in time order, not sorted
    heading(f"PART 2 - ARE STORM LOSSES I.I.D. OVER TIME? (n = {len(x)})")
    print(f"mean {x.mean():.2f}, median {np.median(x):.2f}, largest {x.max():.2f} ($bn, 2024)")
    print(f"continuity: {len(np.unique(x))} distinct values out of {len(x)}")

    # statsmodels reports KPSS p-values only between 0.01 and 0.10
    stat, p, lags, _ = kpss(x, regression="c", nlags="auto")
    print(f"KPSS (H0: stationary):            stat = {stat:.3f}, p = {p:.2f}"
          f"{' (i.e. p >= 0.10)' if p >= 0.10 else ''}, lags = {lags}")

    print("Ljung-Box (H0: no autocorrelation):")
    for lag, row in acorr_ljungbox(x, lags=[5, 10, 20], return_df=True).iterrows():
        print(f"  lag {lag:>2}: Q = {row['lb_stat']:.2f}, p = {row['lb_pvalue']:.2f}")

    Z, p = mann_kendall(x)
    print(f"Mann-Kendall (H0: no trend):      Z = {Z:.2f}, p = {p:.2f}")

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
    print("\nStorms per decade, median and 90% quantile of the loss ($bn, 2024); "
          "2020 = 2020-2024 only:")
    print(table.round(2).to_string())


# PART 3 - EQUAL CAPITAL (thesis, Section 5.3)
# The capital C runs through ES_0.50, ES_0.51, ..., ES_0.97. For every C each
# measure is set to the level at which it equals C, and the RELATIVE WIDTH
#     (upper end - lower end of the 95% interval) / C
# is computed in two ways. A smaller width means a more precise estimate.

def part3_equal_capital(xs):
    """Main result for the storms: interval width of every measure at each capital, by the
    asymptotic formula and by the bootstrap. Returns all results as a table."""
    n = len(xs)

    # a) asymptotic formula, width = 2 * 1.96 * s.e. / C. For VaR this uses the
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

    # b) percentile bootstrap: draw n storms with replacement, re-estimate, repeat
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
    res.to_csv(OUT / "capital_sweep.csv", index=False)

    # printed summary at the levels of Table 4
    show = res[res["level"].isin([0.50, 0.60, 0.70, 0.80, 0.82])]
    by_level = show.groupby("level")
    for column, title in (("rel_width_boot", f"bootstrap, B = {B} (Table 4)"),
                          ("rel_width", "asymptotic formula (VaR: density rule of the paper)")):
        heading(f"PART 3 - RELATIVE WIDTH AT EQUAL CAPITAL: {title}")
        table = show.pivot(index="level", columns="measure", values=column)[MEASURES]
        table = table.map(lambda v: f"{v:.0%}")
        table.insert(0, "storms above C", by_level["obs_above"].first())
        table.insert(0, "capital", by_level["capital"].first().round(2))
        print(table.to_string())
    print(f"largest reliable capital: {res[res.reliable].capital.max():.2f} "
          f"(at least 10 storms above it, Section 3.6)")

    heading("PART 3 - LEVELS THAT GIVE THE CAPITAL ES_0.80 (Table 3)")
    row = res[res["level"] == 0.80].set_index("measure")["param"]
    print(", ".join(f"{m} {row[m]:.3f}" for m in MEASURES))
    print(f"extremile: expected maximum of r = {np.log(0.5) / np.log(row['Extremile']):.1f} losses")
    print(f"expectile: delta / (1 - delta) = {row['Expectile'] / (1 - row['Expectile']):.0f}")
    print(f"\nVaR at the Basel level 0.99: {estimate('VaR', xs, 0.99):.2f}; "
          f"the two largest storms: {xs[-1]:.2f} and {xs[-2]:.2f}")
    return res


# FIGURE 2 OF THE THESIS

# possible tick values on the upper axis (the measure's own level)
OWN_TICKS = {"VaR": [0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99],
             "ES": [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97],
             "Extremile": [0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99],
             "Expectile": [0.8, 0.85, 0.9, 0.95, 0.97, 0.98, 0.99]}
OWN_LABEL = {"VaR": "VaR lygmuo p, atitinkantis šį kapitalą",
             "ES": "ES lygmuo τ, atitinkantis šį kapitalą",
             "Extremile": "Ekstremilio lygmuo τ', atitinkantis šį kapitalą",
             "Expectile": "Ekspektilio lygmuo δ, atitinkantis šį kapitalą"}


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


def reliable_part(s):
    """Capital and bootstrap width, with gaps where the result is not reliable."""
    ok = s["reliable"].astype(bool)
    return s["capital"].where(ok), s["rel_width_boot"].where(ok), ok


def figure_sweep(res, n):
    """One panel per measure (coloured; the other measures in grey), one panel with
    all four, and a panel that explains how to read the figure.
      lower axis   capital, the same for every measure
      upper axis   the level this measure needs to reach that capital
    n = number of storms."""
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))
    axes = axes.ravel()
    for ax in axes[1:5]:
        ax.sharex(axes[0])
        ax.sharey(axes[0])
    xmin = res["capital"].min()
    xmax = res.loc[res["reliable"].astype(bool), "capital"].max() * 1.04    # reliable part only

    for ax, name in zip(axes, MEASURES):
        for k, other in enumerate(m for m in MEASURES if m != name):
            xs, ys, _ = reliable_part(res[res["measure"] == other])
            ax.plot(xs, ys, color=VU_LIGHT_GREY, lw=1.6, zorder=1,
                    label="kiti matai" if k == 0 else None)
        s = res[res["measure"] == name]
        look = LOOK[name]
        xs, ys, ok = reliable_part(s)
        ax.plot(xs, ys, color=look["color"], marker=look["marker"], markevery=6,
                lw=2.4, zorder=3, label=NAME_LT[name])
        # where the reliable range ends: thin vertical line + label
        if ok.any() and not ok.iloc[-1]:
            end = s[ok].iloc[-1]
            ax.axvline(end["capital"], color=look["color"], lw=0.9, ls="--", zorder=2)
            ax.text(end["capital"] + 0.08, 0.04,
                    f"patikimas iki\n{lt_number(end['capital'], 1)} mlrd. $",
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
        top.set_xticklabels([lt_short(t) for t in ticks], fontsize=9, color=look["color"])
        top.set_xlabel(OWN_LABEL[name], fontsize=9, color=look["color"])
        ax.spines["top"].set_visible(True)

    ax = axes[4]                                       # panel 5: all together
    for name in MEASURES:
        xs, ys, _ = reliable_part(res[res["measure"] == name])
        look = LOOK[name]
        ax.plot(xs, ys, color=look["color"], marker=look["marker"], markevery=6,
                lw=2.0, label=NAME_LT[name])
    ax.set_title("Visi matai kartu", fontsize=10, loc="left")
    ax.legend(loc="upper left", fontsize=9)

    for ax in axes[:5]:
        ax.set_xlim(xmin, xmax)
        ax.xaxis.set_major_formatter(lambda v, _: lt_number(v))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.set_xlabel("Kapitalas (mlrd. $, 2024 m. kainomis)", fontsize=9)
        ax.set_ylabel("95% savirankos PI santykinis plotis", fontsize=9)

    ax = axes[5]                                       # panel 6: how to read
    ax.axis("off")
    ax.text(0.02, 0.95,
            "Kaip skaityti šį paveikslą\n\n"
            "Apatinė ašis: kapitalo reikalavimas, mlrd. $.\n"
            "Kiekvienoje reikšmėje visi keturi matai\n"
            "suderinti taip, kad duotų būtent šią sumą.\n\n"
            "Viršutinė ašis (spalvota): lygmuo, kurio reikia\n"
            "kiekvienam matui šiai sumai, pvz., VaR, kai p = 0,95.\n\n"
            "Vertikali ašis: 95% pasikliautinojo intervalo\n"
            "santykinis plotis = (viršutinis − apatinis) / kapitalas.\n"
            "Mažesnis – suma nustatoma tiksliau.\n\n"
            "Už brūkšninės vertikalios linijos virš kapitalo\n"
            "yra mažiau nei 10 stebėjimų, todėl matas\n"
            "nerodomas (ta pati taisyklė visiems keturiems).",
            transform=ax.transAxes, va="top", ha="left", fontsize=9.5,
            color=VU_DARK_GREY, linespacing=1.35)
    figure_title(fig, "Statistinė kaina esant vienodam kapitalui – savirankos metodas "
                      f"(stiprios audros 1980–2024, n = {n})")
    fig.tight_layout()
    save_figure(fig, "sweep_bootstrap_lt")


# RUN EVERYTHING

def main():
    """Runs all parts in order and draws the figure."""
    # the paper's period and dollars, only for the replication
    part1_replication(severe_storms(load_events(last_year=2023, dollars=2023)))

    # own analysis: the full archive 1980-2024 in 2024 dollars
    df = load_events(last_year=2024, dollars=2024)
    xs = severe_storms(df)
    part2_assumptions(df)
    sweep = part3_equal_capital(xs)
    apply_style(**{"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
                   "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
                   "axes.edgecolor": VU_DARK_GREY, "grid.linewidth": 0.8,
                   "lines.linewidth": 2.2, "lines.markersize": 5})
    figure_sweep(sweep, len(xs))


if __name__ == "__main__":
    with log_to(OUT / "storm_output.txt"):
        main()
