"""
S&P 500 DAILY LOSSES (thesis, Chapter 7 and Appendix 3)
=======================================================
Question: which risk measure is estimated most precisely on financial data, when
all four require the same capital?

Daily losses are not independent: calm and turbulent periods alternate. They are
therefore first filtered with an AR(1)-GARCH(1,1) model (McNeil & Frey 2000):
    L_t       = mu_t + sigma_t * Z_t
    mu_t      = phi_0 + phi_1 * L_(t-1)                                  AR(1) mean
    sigma_t^2 = omega + alpha_1 * eps_(t-1)^2 + beta_1 * sigma_(t-1)^2   GARCH(1,1)
with eps_t = L_t - mu_t. The four measures are compared on the standardised
residuals Z_t = (L_t - mu_t) / sigma_t, which are approximately i.i.d. This is a
comparison of the actual capital for the next day, because for all four measures
(thesis, Lemma 7.1)
    capital = mu_(t+1) + sigma_(t+1) * (measure of Z).

The script runs, in this order:                                     thesis
  PART 1  Data and overview figure                                  Fig. 3, Table 19
  PART 2  GARCH model, forecast for the next day                    Table 20, Sec. 7.4
  PART 3  Diagnostics: are the residuals i.i.d.?                    Tables 21, 22
  PART 4  Equal capital, 39 levels from ES_0.80 to ES_0.99          Fig. 4, Tables 8, 23, 24
  PART 5  Regulatory pair VaR_0.99 and ES_0.975                     Table 9 (last two rows)
  PART 6  Short samples: 250 and 1000 days                          Table 25

Output (2. results/sp500):
  fin_output.txt               everything printed by this script
  sp500_garch_residuals.csv    loss, sigma and residual of every day
  fin_sweep.csv                all results of Part 4
  fin_subsamples*.csv          all results of Part 6
  fin_overview, fin_sweep_bootstrap      Figures 3 and 4 of the thesis
  fin_garch_diagnostics, fin_hill, fin_subsamples   additional figures
  fin_*.tex                    tables (English drafts)

Run time: about 2 minutes.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from output_tools import (LOOK, RESIDUALS_CSV, RESULTS, SP500_CSV, VU_BURGUNDY, VU_DARK_GREY,
                          VU_LIGHT_GREY, VU_MID_GREY, VU_PINK, apply_style, banner,
                          figure_title, latex_table, log_to, save_figure)
from risk_measures import (MEASURES, Z95, estimate, estimate_and_se, hill, is_reliable,
                           match_level, observations_above, positions, var_se_paper_rule)

OUT = RESULTS / "sp500"
B = 5000                       # bootstrap resamples (Parts 4 and 5)
SEED = 2026                    # fixed seed: every run gives the same numbers
SWEEP_LEVELS = np.round(np.arange(0.80, 0.9901, 0.005), 3)    # 39 ES levels that define C
REPORT_LEVELS = [0.80, 0.90, 0.95, 0.975, 0.99]               # levels shown in the tables
R_SUB = 2000                   # random subsamples per size (Part 6)
SUB_NS = [250, 1000]           # one year and four years of trading days
SUB_LEVELS = [0.90, 0.95, 0.975, 0.99]


# ======================================================================
# DATA AND MODEL (also used by robustness.py and checks.py)
# ======================================================================
def load_losses(csv=SP500_CSV):
    """Daily losses in %, L_t = -100 ln(P_t / P_(t-1)); positive = the index fell."""
    data = pd.read_csv(csv, parse_dates=["date"], index_col="date")
    return (-100 * np.log(data["close"]).diff()).dropna().rename("loss")


def fit_garch(loss, dist="t", mean="AR", leverage=False, robust=True):
    """Maximum likelihood fit of the volatility model.
    dist      "t" = Student-t innovations (used in the thesis), or "normal"
    mean      "AR" = AR(1) mean (used in the thesis), or "Constant"
    leverage  True = GJR-GARCH: gains and losses affect volatility differently
    robust    True = robust (sandwich) standard errors, False = classical"""
    model = arch_model(loss.values, mean=mean, lags=1 if mean == "AR" else None, vol="GARCH",
                       p=1, o=int(leverage), q=1, dist=dist, rescale=False)
    return model.fit(disp="off", cov_type="robust" if robust else "classic")


def relative_width(name, xs, level, C):
    """Relative width of the asymptotic 95% interval (VaR: Hall-Sheather)."""
    return 2 * Z95 * estimate_and_se(name, xs, level)[1] / C


def bootstrap_width(name, resamples, level, C):
    """Relative width of the percentile bootstrap interval: the middle 95% of the
    estimates from the resamples, divided by the capital C."""
    lo, hi = np.percentile([estimate(name, s, level) for s in resamples], [2.5, 97.5])
    return (hi - lo) / C


def draw_resamples(xs, rng):
    """B bootstrap samples (rows), drawn with replacement and sorted."""
    n = len(xs)
    return np.sort(xs[rng.integers(0, n, (B, n))], axis=1)


# ======================================================================
# PART 1 - DATA AND OVERVIEW
# ======================================================================
# periods marked in the figures: start, end, name
CRISES = [("2000-03-24", "2002-10-09", "dot-com crash"),
          ("2007-10-09", "2009-03-09", "financial crisis"),
          ("2020-02-19", "2020-03-23", "COVID"), ("2025-04-02", "2025-04-08", "tariffs")]


def shade(ax, labels=False):
    """Shade the crisis periods; labels=True also writes their names."""
    for a, b, name in CRISES:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=VU_PINK, alpha=0.12, lw=0)
        if labels:
            ax.text(pd.Timestamp(a), 1.02, name, transform=ax.get_xaxis_transform(),
                    fontsize=8.5, color=VU_BURGUNDY, va="bottom")


def period_label(loss):
    """For example "2000--2026-09"."""
    return f"{loss.index[0].year}--{loss.index[-1]:%Y-%m}"


def part1_data(loss):
    """Describes the daily losses (Table 19) and draws the overview figure (Figure 3)."""
    banner("PART 1 - DATA: S&P 500 daily losses in % (positive = the index fell)")
    # days further than 4 standard deviations from zero, and how many a normal
    # distribution would give
    big = int((loss.abs() > 4 * loss.std()).sum())
    summary = pd.DataFrame({
        "Statistic": ["Trading days (losses)", "Period", "Mean (%)", "Standard deviation (%)",
                      "Skewness", "Excess kurtosis", "Largest loss (%)", "Largest gain (%)",
                      "Days beyond 4 s.d. (normal: expected)"],
        "Value": [f"{len(loss)}", f"{loss.index[0].date()} to {loss.index[-1].date()}",
                  f"{loss.mean():.3f}", f"{loss.std():.3f}", f"{stats.skew(loss):.2f}",
                  f"{stats.kurtosis(loss):.1f}",
                  f"{loss.max():.1f} ({loss.idxmax().date()})",
                  f"{-loss.min():.1f} ({loss.idxmin().date()})",
                  f"{big} ({len(loss) * 2 * stats.norm.sf(4):.1f})"]})
    print(summary.to_string(index=False))
    latex_table(summary, OUT / "fin_data_summary.tex",
                f"S\\&P 500 daily losses, {period_label(loss)}", "tab:fin-data")

    # --- figure: price, losses, rolling volatility, distribution
    data = pd.read_csv(SP500_CSV, parse_dates=["date"], index_col="date")
    vol = loss.rolling(21).std()
    fig, axes = plt.subplots(4, 1, figsize=(11, 13))
    ax = axes[0]
    ax.plot(data.index, data["close"], color=VU_BURGUNDY, lw=1.2)
    ax.set_yscale("log")
    shade(ax, labels=True)
    ax.set_title("1. S&P 500 closing price (log scale)", loc="left", fontweight="bold", pad=18)
    ax.set_ylabel("Index level")
    ax = axes[1]
    ax.plot(loss.index, loss, color=VU_DARK_GREY, lw=0.4)
    shade(ax)
    ax.set_title("2. Daily loss in % (positive = the index fell)", loc="left", fontweight="bold")
    ax.set_ylabel("Loss (%)")
    ax = axes[2]
    ax.plot(vol.index, vol, color=VU_BURGUNDY, lw=1.0)
    shade(ax)
    ax.set_title("3. 21-day rolling standard deviation of the losses", loc="left",
                 fontweight="bold")
    ax.set_ylabel("Std. dev. (%)")
    ax = axes[3]
    bins = np.linspace(loss.min(), loss.max(), 120)
    ax.hist(loss, bins=bins, density=True, color=VU_BURGUNDY, alpha=0.75, label="daily losses")
    xs = np.linspace(loss.min(), loss.max(), 400)
    ax.plot(xs, stats.norm.pdf(xs, loss.mean(), loss.std()), color=VU_DARK_GREY, ls="--",
            lw=1.8, label="normal, same mean and s.d.")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1)
    ax.set_title("4. Distribution of daily losses (log scale)", loc="left", fontweight="bold")
    ax.set_xlabel("Loss (%)")
    ax.set_ylabel("Density (log scale)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_figure(fig, OUT, "fin_overview")


# ======================================================================
# PART 2 - AR(1)-GARCH(1,1) WITH STUDENT-t INNOVATIONS (thesis, Section 7.2)
# ======================================================================
def part2_garch(loss):
    """Fit the model, save the residuals; returns residuals, volatility, parameters."""
    banner("PART 2 - AR(1)-GARCH(1,1) with Student-t innovations")
    fit = fit_garch(loss)
    par, se = fit.params, fit.std_err
    names = {"Const": "phi_0 (constant)", "y[1]": "phi_1 (AR(1))", "omega": "omega",
             "alpha[1]": "alpha_1 (ARCH)", "beta[1]": "beta_1 (GARCH)",
             "nu": "nu (t degrees of freedom)"}
    table = pd.DataFrame({"Parameter": [names[k] for k in par.index],
                          "Estimate": [f"{v:.4f}" for v in par.values],
                          "Std. error": [f"{v:.4f}" for v in se.values],
                          "t-statistic": [f"{v:.1f}" for v in (par / se).values]})
    print(table.to_string(index=False))
    latex_table(table, OUT / "fin_garch_params.tex",
                "AR(1)-GARCH(1,1) with Student-t innovations fitted to S\\&P 500 daily losses",
                "tab:fin-garch")
    print(f"log-likelihood {fit.loglikelihood:.1f}, AIC {fit.aic:.1f}, BIC {fit.bic:.1f}")

    # a volatility shock fades like (alpha_1 + beta_1)^k after k days
    persistence = par["alpha[1]"] + par["beta[1]"]
    print(f"persistence alpha_1 + beta_1 = {persistence:.4f}, half of a volatility shock is "
          f"gone after {np.log(0.5) / np.log(persistence):.0f} trading days")

    # the first day has no previous loss for the AR(1) term, so it is dropped
    z = pd.Series(fit.std_resid, index=loss.index, name="z").dropna()
    sigma = pd.Series(fit.conditional_volatility, index=loss.index, name="sigma").loc[z.index]
    pd.concat([loss.loc[z.index], sigma, z], axis=1).to_csv(RESIDUALS_CSV)
    print(f"volatility sigma_t: from {sigma.min():.2f}% to {sigma.max():.2f}% "
          f"({sigma.idxmax().date()}), median {sigma.median():.2f}%")

    # --- example in Sections 7.4 and 7.5: capital for the next trading day
    forecast = fit.forecast(horizon=1)
    mu_next = forecast.mean.iloc[-1, 0]
    sigma_next = np.sqrt(forecast.variance.iloc[-1, 0])
    xs = np.sort(z.values)
    C, se_C = estimate_and_se("ES", xs, 0.975)
    lo, mid, hi = (mu_next + sigma_next * c for c in (C - Z95 * se_C, C, C + Z95 * se_C))
    print(f"\nforecast for the day after {loss.index[-1].date()}: mu = {mu_next:.3f}%, "
          f"sigma = {sigma_next:.3f}%\n"
          f"ES_0.975 of the residuals = {C:.3f}  ->  capital = {mid:.2f}% of the portfolio, "
          f"95% interval [{lo:.2f}%, {hi:.2f}%]")
    return z, sigma, par


# ======================================================================
# PART 3 - ARE THE RESIDUALS I.I.D.? (thesis, Section 7.3)
#   Ljung-Box test  H0: no autocorrelation up to the lag. Applied to a series and
#                   to its squares (autocorrelated squares = volatility clusters)
#   ARCH-LM test    H0: no volatility clusters
# Before filtering both tests reject H0; after filtering they do not.
# ======================================================================
def part3_diagnostics(loss, z, sigma, nu):
    """Tests whether the GARCH model removed the dependence: Ljung-Box and ARCH-LM tests for
    the losses and for the residuals (Tables 21, 22), a diagnostic figure and the Hill plot.
    nu = degrees of freedom of the fitted Student-t distribution."""
    banner("PART 3 - DIAGNOSTICS: is Z approximately i.i.d.?")
    rows = []
    for label, series in (("loss L", loss), ("loss squared L^2", loss ** 2),
                          ("residual Z", z), ("residual squared Z^2", z ** 2)):
        lb = acorr_ljungbox(series.values, lags=[10, 20], return_df=True)
        rows.append([label, f"{lb.lb_stat.iloc[0]:.1f}", f"{lb.lb_pvalue.iloc[0]:.3f}",
                     f"{lb.lb_stat.iloc[1]:.1f}", f"{lb.lb_pvalue.iloc[1]:.3f}"])
    lb_tab = pd.DataFrame(rows, columns=["Series", "Q(10)", "p-value (10)", "Q(20)",
                                         "p-value (20)"])
    print("Ljung-Box test (H0: no autocorrelation up to the lag)")
    print(lb_tab.to_string(index=False))
    rows = []
    for label, series in (("loss L", loss), ("residual Z", z)):
        stat, pval, _, _ = het_arch(series.values - series.mean(), nlags=10)
        rows.append([label, f"{stat:.1f}", f"{pval:.3f}"])
    jb_l, jb_z = stats.jarque_bera(loss), stats.jarque_bera(z)
    arch_tab = pd.DataFrame(rows, columns=["Series", "ARCH-LM(10)", "p-value"])
    print("\nEngle's ARCH-LM test (H0: no conditional heteroskedasticity)")
    print(arch_tab.to_string(index=False))
    print(f"\nJarque-Bera: loss {jb_l.statistic:.0f} (p = {jb_l.pvalue:.3g}), "
          f"Z {jb_z.statistic:.0f} (p = {jb_z.pvalue:.3g})  -> non-normal, as expected")
    latex_table(lb_tab, OUT / "fin_ljungbox.tex",
                "Ljung--Box tests before and after GARCH filtering",
                "tab:fin-lb")
    latex_table(arch_tab, OUT / "fin_archlm.tex",
                "ARCH-LM tests before and after GARCH filtering", "tab:fin-arch")

    # --- tail index of the largest residuals (Hill estimator) for different k
    xs = np.sort(z.values)
    ks = np.arange(20, 801, 5)
    hills = np.array([hill(xs, k) for k in ks])
    pick = [50, 100, 200, 300, 500]
    print("\nHill tail index of the loss tail of Z: " +
          ", ".join(f"k = {k}: {hill(xs, k):.2f}" for k in pick))
    print(f"for comparison: Student-t fitted in the GARCH, nu = {nu:.2f} (tail index = nu)")
    hill_tab = pd.DataFrame({"k (largest residuals)": pick,
                             "Hill estimate": [f"{hill(xs, k):.2f}" for k in pick]})
    latex_table(hill_tab, OUT / "fin_hill.tex",
                "Hill estimates of the tail index of the standardised residuals", "tab:fin-hill")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ks, hills, color=VU_BURGUNDY)
    ax.axhline(nu, color=VU_DARK_GREY, ls="--", lw=1.2,
               label=f"Student-t of the GARCH fit: nu = {nu:.1f}")
    ax.axhline(2, color=VU_PINK, ls=":", lw=1.2, label="finite-variance boundary (2)")
    ax.set_xlabel("Number k of largest residuals used")
    ax.set_ylabel("Hill estimate of the tail index")
    ax.legend()
    ax.set_title("Tail index of the GARCH residuals (loss tail)", color=VU_BURGUNDY,
                 fontweight="bold")
    fig.tight_layout()
    save_figure(fig, OUT, "fin_hill")

    # --- figure: volatility, residuals, autocorrelations, QQ-plot
    def acf(x, lags=30):
        """Autocorrelations at lags 1, ..., 30."""
        x = np.asarray(x) - np.mean(x)
        return np.array([np.corrcoef(x[:-k], x[k:])[0, 1] for k in range(1, lags + 1)])

    band = 1.96 / np.sqrt(len(z))          # 95% band of a series without autocorrelation
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    ax = axes[0, 0]
    ax.plot(sigma.index, sigma, color=VU_BURGUNDY, lw=0.8)
    shade(ax)
    ax.set_title("GARCH volatility sigma_t (%)", loc="left", fontweight="bold")
    ax = axes[0, 1]
    ax.plot(z.index, z, color=VU_DARK_GREY, lw=0.35)
    shade(ax)
    ax.set_title("Standardised residuals Z_t", loc="left", fontweight="bold")
    for j, (lab, raw, filt) in enumerate((("losses", loss, z),
                                          ("squared losses", loss ** 2, z ** 2))):
        ax = axes[1, j]
        lags = np.arange(1, 31)
        ax.bar(lags - 0.2, acf(raw), width=0.4, color=VU_MID_GREY, label="before (L)", zorder=2)
        ax.bar(lags + 0.2, acf(filt), width=0.4, color=VU_BURGUNDY, label="after (Z)", zorder=2)
        ax.axhspan(-band, band, color=VU_LIGHT_GREY, alpha=0.6, lw=0, zorder=0)
        ax.set_title(f"Autocorrelation of {lab}", loc="left", fontweight="bold")
        ax.set_xlabel("Lag (days)")
        ax.legend(fontsize=8.5)
    ax = axes[2, 0]
    q = np.linspace(0.5 / len(z), 1 - 0.5 / len(z), len(z))
    theo = stats.t.ppf(q, nu) * np.sqrt((nu - 2) / nu)
    ax.scatter(theo, np.sort(z.values), s=4, color=VU_BURGUNDY)
    lim = [theo.min(), theo.max()]
    ax.plot(lim, lim, color=VU_DARK_GREY, ls="--", lw=1)
    ax.set_xlabel("Quantiles of the fitted standardised Student-t")
    ax.set_ylabel("Ordered residuals Z")
    ax.set_title("QQ-plot against the fitted Student-t", loc="left", fontweight="bold")
    ax = axes[2, 1]
    ax.axis("off")
    ax.text(0.02, 0.95, "How to read this figure\n\n"
            "Top: GARCH removes the volatility clusters;\n"
            "the residuals Z look homogeneous over time.\n\n"
            "Middle: bars outside the grey band are significant\n"
            "autocorrelations. Squared losses (before) are\n"
            "strongly autocorrelated: volatility clustering.\n"
            "After filtering, the bars stay inside the band.\n\n"
            "Bottom left: points on the dashed line mean the\n"
            "Student-t fits the residuals. The right end is the\n"
            "loss tail used in the analysis.",
            transform=ax.transAxes, va="top", fontsize=9.5, linespacing=1.35)
    figure_title(fig, "AR(1)-GARCH(1,1)-t filtering: diagnostics")
    fig.tight_layout()
    save_figure(fig, OUT, "fin_garch_diagnostics")


# ======================================================================
# PART 4 - EQUAL CAPITAL ON THE RESIDUALS (thesis, Section 7.5)
# C runs through 39 values, ES_0.80, ES_0.805, ..., ES_0.99, in units of the next
# day's volatility. Every measure is set to the level at which it equals C.
#   main result  relative width of the asymptotic interval (VaR: Hall-Sheather)
#   check        relative width of the percentile bootstrap interval
# ======================================================================
def part4_equal_capital(xs, resamples):
    """Main result for the S&P 500: the interval width of every measure at 39 capital values.
    xs = sorted residuals, resamples = sorted bootstrap samples. Returns all results."""
    n = len(xs)
    banner(f"PART 4 - EQUAL CAPITAL ON THE RESIDUALS (n = {n}, B = {B} bootstrap resamples)")
    rows = []
    for tau in SWEEP_LEVELS:
        C = estimate("ES", xs, tau)
        for m in MEASURES:
            level = tau if m == "ES" else match_level(m, xs, C)
            # for comparison: VaR interval with the density rule of the paper
            paper = 2 * Z95 * var_se_paper_rule(xs, level) / C if m == "VaR" else np.nan
            rows.append(dict(level=tau, capital=C, measure=m, param=level,
                             rel_width_formula=relative_width(m, xs, level, C),
                             rel_width_var_paper_rule=paper,
                             rel_width_boot=bootstrap_width(m, resamples, level, C),
                             reliable=is_reliable(xs, C),
                             obs_above=observations_above(xs, C)))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "fin_sweep.csv", index=False)

    # --- printed tables and LaTeX drafts at the five levels of the thesis
    show = res[res.level.isin(REPORT_LEVELS)].assign(
        ratio=lambda d: d.rel_width_formula / d.rel_width_boot)
    by_level = show.groupby("level")

    def table(column):
        return show.pivot(index="level", columns="measure", values=column)[MEASURES]
    levels = table("param")
    levels.insert(0, "capital", by_level.capital.first())
    levels["obs. above C"] = by_level.obs_above.first()
    formula, boot, ratio = table("rel_width_formula"), table("rel_width_boot"), table("ratio")
    print("levels that give the same capital (Table 23):")
    print(levels.round(4).to_string())
    print("\nMAIN: relative width of the asymptotic interval (Table 8):")
    print(formula.map(lambda v: f"{v:.1%}").to_string())
    print("\nCHECK: relative width of the bootstrap interval (Table 24):")
    print(boot.map(lambda v: f"{v:.1%}").to_string())
    print("\nasymptotic width / bootstrap width (Table 24, in brackets):")
    print(ratio.map(lambda v: f"{v:.2f}").to_string())
    all_ratios = (res.rel_width_formula / res.rel_width_boot).groupby(res.measure)
    print("over all 39 levels: " + ", ".join(
        f"{m} {all_ratios.min()[m]:.2f}-{all_ratios.max()[m]:.2f}" for m in MEASURES))
    var = show[show.measure == "VaR"]
    print("\nVaR with the paper's density rule (bootstrap width in brackets): " + ", ".join(
        f"ES-{t * 100:g}: {p:.1%} ({b:.1%})" for t, p, b in
        zip(var.level, var.rel_width_var_paper_rule, var.rel_width_boot)))

    out = formula.reset_index()
    out.insert(1, "Capital", by_level.capital.first().values)
    out.columns = ["ES level", "Capital"] + MEASURES
    latex_table(out, OUT / "fin_sweep.tex", "Relative width of the asymptotic 95\\% interval at "
                "equal capital (VaR: Hall--Sheather), GARCH residuals of S\\&P 500 losses",
                "tab:fin-sweep",
                fmt={**{m: (lambda v: f"{v:.1%}") for m in MEASURES},
                     "Capital": lambda v: f"{v:.2f}", "ES level": lambda v: f"{v:g}"})
    chk = pd.DataFrame({"ES level": boot.index})
    for m in MEASURES:
        chk[m] = [f"{b:.1%} ({r:.2f})" for b, r in zip(boot[m], ratio[m])]
    latex_table(chk, OUT / "fin_sweep_check.tex", "Bootstrap relative width of the 95\\% interval "
                "(in brackets: formula width / bootstrap width), GARCH residuals of S\\&P 500 "
                "losses", "tab:fin-sweep-check", fmt={"ES level": lambda v: f"{v:g}"})
    return res


# possible tick values on the upper axis (the measure's own level)
OWN_TICKS = {"VaR": [0.94, 0.96, 0.97, 0.98, 0.99, 0.995],
             "ES": [0.80, 0.85, 0.90, 0.95, 0.975, 0.99],
             "Extremile": [0.90, 0.95, 0.97, 0.98, 0.99, 0.995],
             "Expectile": [0.97, 0.98, 0.99, 0.995, 0.998]}


def spread_ticks(candidates, cap_v, par_v, min_gap):
    """Candidate levels inside the plotted range that are at least `min_gap` apart
    on the capital axis, so that the tick labels do not overlap."""
    chosen, last = [], -np.inf
    for t in candidates:
        if par_v.min() <= t <= par_v.max():
            c = np.interp(t, par_v, cap_v)
            if c - last >= min_gap:
                chosen.append(t)
                last = c
    return chosen


def figure_sweep(res, n, period):
    """Figure 4 of the thesis: one panel per measure (the others in grey), one with
    all four, and a panel that explains how to read the figure."""
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))
    axes = axes.ravel()
    for ax in axes[1:5]:
        ax.sharex(axes[0])
        ax.sharey(axes[0])
    for ax, m in zip(axes, MEASURES):
        for o in MEASURES:
            if o != m:
                s = res[res.measure == o]
                ax.plot(s.capital, s.rel_width_formula.where(s.reliable), color=VU_LIGHT_GREY,
                        lw=1.6)
        s = res[res.measure == m]
        ax.plot(s.capital, s.rel_width_boot.where(s.reliable), color=LOOK[m]["color"],
                lw=1.0, ls=":", label="bootstrap (check)")
        ax.plot(s.capital, s.rel_width_formula.where(s.reliable), color=LOOK[m]["color"],
                marker=LOOK[m]["marker"], markevery=6, lw=2.4, label=m)
        ax.legend(loc="upper left", fontsize=8.5)
        ax.set_title(m, loc="left", fontweight="bold", color=LOOK[m]["color"])
        # upper axis: same capital scale; each level is written at the capital it gives
        top = ax.secondary_xaxis("top")
        ticks = spread_ticks(OWN_TICKS[m], s.capital.values, s.param.values, min_gap=0.25)
        top.set_xticks(np.interp(ticks, s.param.values, s.capital.values))
        top.set_xticklabels([f"{t:g}" for t in ticks], fontsize=8.5, color=LOOK[m]["color"])
        top.set_xlabel(f"{m} level at this capital", fontsize=9, color=LOOK[m]["color"])
        ax.spines["top"].set_visible(True)
    ax = axes[4]
    for m in MEASURES:
        s = res[res.measure == m]
        ax.plot(s.capital, s.rel_width_formula.where(s.reliable), color=LOOK[m]["color"],
                marker=LOOK[m]["marker"], markevery=6, label=m)
    ax.set_title("All measures together", loc="left", fontsize=10)
    ax.legend(loc="upper left")
    for ax in axes[:5]:
        ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.025))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}")
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.set_xlabel("Capital (standardised loss, units of sigma_t)", fontsize=9)
        ax.set_ylabel("Relative width of 95% CI (formula)", fontsize=9)
    axes[5].axis("off")
    axes[5].text(0.02, 0.95, "How to read this figure\n\n"
                 "Data: GARCH-standardised S&P 500 losses,\n"
                 f"n = {n} days, {period.replace('--', ' to ')}.\n\n"
                 "Bottom axis: capital for one day, in units of\n"
                 "that day's volatility; capital = mu + sigma_t x value.\n"
                 "All four measures are tuned to this capital;\n"
                 "the top axis shows each measure's own level.\n\n"
                 "Vertical axis: relative width of the asymptotic\n"
                 "95% interval (VaR: Hall-Sheather). Lower = more\n"
                 "precise. Dotted: bootstrap width, as a check.",
                 transform=axes[5].transAxes, va="top", fontsize=9.5, linespacing=1.35)
    figure_title(fig, f"Statistical price at equal capital, S&P 500 GARCH residuals (n = {n})")
    fig.tight_layout()
    save_figure(fig, OUT, "fin_sweep_bootstrap")


# ======================================================================
# PART 5 - REGULATORY PAIR (thesis, Section 7.6, last two rows of Table 9)
# The Basel rules replaced VaR_0.99 by ES_0.975. These two require different
# capital, so ES is also taken at the level where it equals VaR_0.99.
# ======================================================================
def part5_basel_pair(xs, resamples):
    """Widths of VaR_0.99, ES_0.975 and ES at the capital of VaR_0.99 on the residuals."""
    banner("PART 5 - REGULATORY PAIR: VaR-99 (Basel II) and ES-97.5 (current rules)")
    var99 = estimate("VaR", xs, 0.99)
    tau_equal = match_level("ES", xs, var99)                 # ES at this level = VaR-99
    rows = []
    for label, m, level in (("VaR-99", "VaR", 0.99), ("ES-97.5", "ES", 0.975),
                            ("ES, capital of VaR-99", "ES", tau_equal)):
        value = estimate(m, xs, level)
        used = observations_above(xs, value) if m == "VaR" else \
            int(np.sum(positions(len(xs)) > level))
        rows.append([label, f"{level:.4f}", f"{value:.3f}",
                     f"{relative_width(m, xs, level, value):.1%}",
                     f"{bootstrap_width(m, resamples, level, value):.1%}", f"{used}"])
    table = pd.DataFrame(rows, columns=["Measure", "Level", "Value (units of sigma)",
                                        "Rel. width (formula)", "Rel. width (bootstrap)",
                                        "Observations in the tail"])
    print(table.to_string(index=False))
    latex_table(table, OUT / "fin_basel.tex",
                "Basel pair on the GARCH residuals of S\\&P 500 losses", "tab:fin-basel")

    # the bootstrap width of VaR jumps with the level, because VaR depends only on
    # the few observations next to the quantile
    widths = [bootstrap_width("VaR", resamples, p, estimate("VaR", xs, p))
              for p in np.arange(0.989, 0.9911, 0.00025)]
    print(f"bootstrap width of VaR for p from 0.989 to 0.991: "
          f"{min(widths):.1%} to {max(widths):.1%}")


# ======================================================================
# PART 6 - SHORT SAMPLES (thesis, Section 7.7 and Table 25)
# The 6724 residuals are treated as the whole population. From them 2000 random
# samples of 250 days (one year) and 1000 days (four years) are drawn without
# replacement. Because the full-sample values are known, the real spread of the
# estimates and the real coverage of the intervals can be measured.
# ======================================================================
def part6_short_samples(xs, rng):
    """Precision and coverage for samples of 250 and 1000 residuals (Table 25)."""
    banner(f"PART 6 - SUBSAMPLES OF SIZE {SUB_NS} ({R_SUB} each), reference = full sample")
    ref = {}                       # capital and matched levels from the full sample
    for lev in SUB_LEVELS:
        C = estimate("ES", xs, lev)
        ref[lev] = (C, {m: (lev if m == "ES" else match_level(m, xs, C)) for m in MEASURES})
    rows, raw = [], []
    for n in SUB_NS:
        est = {(lev, m): [] for lev in SUB_LEVELS for m in MEASURES}
        hit = {(lev, m): 0 for lev in SUB_LEVELS for m in MEASURES}
        for _ in range(R_SUB):
            s = np.sort(rng.choice(xs, n, replace=False))
            for lev in SUB_LEVELS:
                C, params = ref[lev]
                for m in MEASURES:
                    e, se = estimate_and_se(m, s, params[m])
                    est[(lev, m)].append(e)
                    hit[(lev, m)] += abs(e - C) <= Z95 * se
        for lev in SUB_LEVELS:
            C = ref[lev][0]
            for m in MEASURES:
                e = np.array(est[(lev, m)])
                lo, hi = np.percentile(e, [2.5, 97.5])
                rows.append(dict(n=n, level=lev, measure=m, capital=C,
                                 rel_width=(hi - lo) / C, bias=e.mean() / C - 1,
                                 coverage=hit[(lev, m)] / R_SUB,
                                 obs_above=n * np.mean(xs > C)))
                raw += [(n, lev, m, v / C) for v in e]
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "fin_subsamples.csv", index=False)
    raw = pd.DataFrame(raw, columns=["n", "level", "measure", "ratio"])
    raw.to_csv(OUT / "fin_subsamples_raw.csv", index=False)
    for n in SUB_NS:
        sub = res[res.n == n]
        cell = sub.assign(c=[f"{w:.0%} ({c:.0%})" for w, c in zip(sub.rel_width, sub.coverage)])
        print(f"\nn = {n}: relative width of the estimates (coverage of the 95% interval)")
        print(cell.pivot(index="level", columns="measure", values="c")[MEASURES].to_string())
        print("expected observations above the capital: " +
              ", ".join(f"ES-{l * 100:g}: {o:.1f}" for l, o in
                        sub.groupby("level").obs_above.first().items()))
    out = res.assign(**{"Rel. width": res.rel_width.map(lambda v: f"{v:.0%}"),
                        "Coverage": res.coverage.map(lambda v: f"{v:.0%}"),
                        "ES level": res.level.map(lambda v: f"{v:g}")})
    latex_table(out[["n", "ES level", "measure", "Rel. width", "Coverage"]].rename(
        columns={"measure": "Measure"}), OUT / "fin_subsamples.tex",
        "Precision and interval coverage in subsamples of the GARCH residuals",
        "tab:fin-sub")
    figure_subsamples(raw, res)


def figure_subsamples(raw, res, levels=(0.90, 0.975)):
    """Boxplots of estimate / full-sample capital; whiskers = middle 95%."""
    fig, axes = plt.subplots(len(levels), len(SUB_NS), squeeze=False,
                             figsize=(4.2 * len(SUB_NS), 3.8 * len(levels)))
    for i, lev in enumerate(levels):
        for j, n in enumerate(SUB_NS):
            ax = axes[i, j]
            data = [raw[(raw.n == n) & (raw.level == lev) & (raw.measure == m)].ratio
                    for m in MEASURES]
            bp = ax.boxplot(data, whis=(2.5, 97.5), showfliers=False, patch_artist=True,
                            widths=0.6, medianprops=dict(color="white", lw=2))
            for k, m in enumerate(MEASURES):
                bp["boxes"][k].set(facecolor=LOOK[m]["color"], edgecolor=LOOK[m]["color"])
                for part in ("whiskers", "caps"):
                    for line in bp[part][2 * k:2 * k + 2]:
                        line.set(color=LOOK[m]["color"], lw=1.5)
            ax.axhline(1, color=VU_DARK_GREY, ls="--", lw=1)
            ax.set_xticks(range(1, 5))
            ax.set_xticklabels(MEASURES, fontsize=9)
            ax.grid(axis="x", visible=False)
            obs = res[(res.n == n) & (res.level == lev)].obs_above.iloc[0]
            ax.set_title(f"n = {n}, capital = ES-{lev * 100:g}  (~{obs:.0f} obs. above)",
                         loc="left", fontweight="bold", fontsize=10)
            if j == 0:
                ax.set_ylabel("Estimate / full-sample capital")
    fig.text(0.5, -0.03, f"Each box: {R_SUB} random subsamples of the GARCH residuals; whiskers = "
             "middle 95%. n = 250 is the Basel one-year window.", ha="center", fontsize=9)
    figure_title(fig, "Precision at regulatory sample sizes (S&P 500 GARCH residuals)")
    fig.tight_layout()
    save_figure(fig, OUT, "fin_subsamples")


# ======================================================================
# RUN EVERYTHING
# ======================================================================
def main():
    """Runs all parts in order."""
    apply_style(**{"lines.linewidth": 2.0})
    loss = load_losses()
    part1_data(loss)
    z, sigma, par = part2_garch(loss)
    part3_diagnostics(loss, z, sigma, par["nu"])

    xs = np.sort(z.values)
    rng = np.random.default_rng(SEED)
    resamples = draw_resamples(xs, rng)            # the same resamples in Parts 4 and 5
    sweep = part4_equal_capital(xs, resamples)
    figure_sweep(sweep, len(xs), period_label(loss))
    part5_basel_pair(xs, resamples)
    draw_resamples(xs, rng)      # not used; it moves the generator to the state in which the
    #                              subsamples of Table 25 were drawn, so they are reproduced
    part6_short_samples(xs, rng)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with log_to(OUT / "fin_output.txt"):
        main()
