"""
FINANCIAL DATA ANALYSIS - S&P 500 daily losses, GARCH-filtered
==============================================================
Third empirical part of the thesis, after the storms and the simulation.
Reads the CSV named in CSV below (folder 0. data) and runs, in order
(outputs go to 2. results/sp500):

PART 1  Data and overview figure: price, daily losses, rolling volatility,
        distribution vs normal                      -> fin_overview
PART 2  AR(1)-GARCH(1,1) with Student-t innovations, fitted to the daily
        losses (the specification of McNeil & Frey 2000):
          L_t = mu_t + sigma_t Z_t,  mu_t = c + phi L_{t-1},
          sigma_t^2 = omega + alpha (L_{t-1} - mu_{t-1})^2 + beta sigma_{t-1}^2
        standardised residuals Z_t = (L_t - mu_t) / sigma_t
PART 3  Diagnostic tests: is Z approximately i.i.d.?
          Ljung-Box on L, L^2, Z, Z^2 (lags 10 and 20)
          Engle's ARCH-LM test on L and Z
          Jarque-Bera (normality), Hill tail index of the loss tail of Z
                                                    -> fin_garch_diagnostics, fin_hill
PART 4  The thesis analysis on Z (full sample, n = 6724): matched-capital
        sweep from ES-80 to ES-99. MAIN width: the asymptotic formula of
        Debrauwer et al. (VaR: Hall-Sheather sparsity), validated in the
        simulation. CHECK: the percentile bootstrap (B = 5000).
                                                    -> fin_sweep_bootstrap
PART 5  Basel pair: VaR-99 vs ES-97.5, own levels and matched capital
PART 6  Regulatory sample sizes: 2000 random subsamples of n = 250 and 1000
        from Z; spread of the estimates and coverage of the intervals, with
        the full-sample value as reference          -> fin_subsamples

Why the analysis on Z is the analysis of capital: all four measures are
translation equivariant and positively homogeneous, so for the next day
rho(L_{t+1}) = mu_{t+1} + sigma_{t+1} * rho(Z). Comparing the measures on Z compares
them for the actual capital, up to tomorrow's volatility.

Tables are saved as LaTeX in the VU MIF template style (fin_*.tex).
Requirements:  pip install numpy pandas scipy matplotlib arch statsmodels
Runtime: a few minutes (Part 6 and the bootstrap are the slow parts).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy import stats
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from lt_figures import save_lithuanian
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

HERE = Path(__file__).parent
# ---- folder layout (MASTER/) ---------------------------------------------
#   0. data/            input data          1. thesis scripts/  this script
#   2. results/<part>/  tables, figures     3. simulation/      simulation.py + results
#   graphs_lt/          Lithuanian figures (written by lt_figures.py)
ROOT = HERE.parent
DATA = ROOT / "0. data"
RESULTS = ROOT / "2. results"
OUT = RESULTS / "sp500"           # outputs; other scripts that import save() and
OUT.mkdir(parents=True, exist_ok=True)   # latex_table() set financial_analysis.OUT
CSV = DATA / "sp500_daily_2000_2026Q3.csv"   # data file made by the download script
PERIOD = "2000--2026Q3"                         # set from the data in part1()
Z95 = 1.96
B = 5000                       # bootstrap resamples (Parts 4 and 5)
R_SUB = 2000                   # random subsamples per size (Part 6)
SUB_NS = [250, 1000]           # Basel window (one year) and four years
SUB_LEVELS = [0.90, 0.95, 0.975, 0.99]
SWEEP_LEVELS = np.round(np.arange(0.80, 0.9901, 0.005), 3)
MIN_TAIL_OBS = 10              # same single reliability rule as the storms and the
                               # simulation: >= 10 observations above the estimate
SHOW_TITLES = True             # False for the thesis (LaTeX caption instead)
SHOW_FIGURE_WINDOWS = False    # True: open the figures at the end
MAKE_LITHUANIAN = True        # also save every figure in Lithuanian: graphs_lt/name_lt.pdf/.png
                              # (translations: lt_figures.py)
MEASURES = ["VaR", "ES", "Extremile", "Expectile"]
rng = np.random.default_rng(2026)

# ---------------------------------------------------------------- style
VU_BURGUNDY, VU_PINK = "#78003F", "#E64164"
VU_DARK_GREY, VU_LIGHT_GREY, VU_MID_GREY = "#414141", "#DCDCDC", "#8C8C8C"
LOOK = {"VaR": dict(color=VU_MID_GREY, marker="D"), "ES": dict(color=VU_BURGUNDY, marker="o"),
        "Extremile": dict(color=VU_PINK, marker="s"), "Expectile": dict(color=VU_DARK_GREY, marker="v")}
mpl.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": VU_LIGHT_GREY, "text.color": VU_DARK_GREY,
                     "axes.labelcolor": VU_DARK_GREY, "xtick.color": VU_DARK_GREY,
                     "ytick.color": VU_DARK_GREY, "legend.frameon": False,
                     "savefig.bbox": "tight", "lines.linewidth": 2.0})


def banner(text, width=78):
    print("\n" + "=" * width + f"\n{text}\n" + "=" * width)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300)
    print(f"saved {name}.pdf and .png")
    if MAKE_LITHUANIAN:
        save_lithuanian(fig, OUT / name)


def title(fig_or_ax, text, **kw):
    if SHOW_TITLES:
        (fig_or_ax.suptitle if hasattr(fig_or_ax, "suptitle") else fig_or_ax.set_title)(
            text, color=VU_BURGUNDY, fontweight="bold", **kw)


def latex_table(df, path, caption, label, fmt=None):
    """Table in the VU MIF template style: [H], caption above, |c| rules, \\hline."""
    fmt = fmt or {}
    cols = "|" + "|".join("l" if i == 0 else "c" for i in range(len(df.columns))) + "|"
    esc = lambda s: str(s).replace("%", r"\%").replace("_", r"\_")
    lines = [r"\begin{table}[H]", r"    \centering", f"    \\caption{{{caption}}}",
             f"    \\begin{{tabular}}{{{cols}}}", r"        \hline",
             "        " + " & ".join(esc(c) for c in df.columns) + r" \\", r"        \hline"]
    for _, row in df.iterrows():
        cells = [esc(fmt[c](v)) if c in fmt else esc(v) for c, v in row.items()]
        lines += ["        " + " & ".join(cells) + r" \\", r"        \hline"]
    lines += [r"    \end{tabular}", f"    \\label{{{label}}}", r"\end{table}"]
    (OUT / path).write_text("\n".join(lines) + "\n")


# ======================================================================
# ESTIMATORS AND STANDARD ERRORS (as in the storm and simulation scripts)
# ======================================================================
def positions(n):
    return np.arange(1, n + 1) / (n + 1)


def d_ES(u, t):
    return np.where(u > t, 1.0 / (1.0 - t), 0.0)


def d_extremile(u, t):
    r = np.log(0.5) / np.log(t)
    return r * u ** (r - 1.0)


DIST = {"ES": d_ES, "Extremile": d_extremile}


def e_M(xs, d, t):
    w = d(positions(len(xs)), t)
    return np.sum(w * xs) / np.sum(w)


def se_eq18(xs, d, t):
    n = len(xs)
    i = np.arange(1, n)
    F = i / n
    a = d(i / (n + 1), t) * np.diff(xs)
    after = np.concatenate([np.cumsum(a[::-1])[::-1][1:], [0.0]])
    return np.sqrt(max(np.sum(F * a * (a + 2 * after)) - np.sum(a * F) ** 2, 0.0) / n)


def se_eM(xs, d, t):
    return se_eq18(xs, d, t) / np.mean(d(positions(len(xs)), t))


def var_est(xs, p):
    return float(np.interp(p, positions(len(xs)), xs))


def var_se_hall_sheather(xs, p):
    n = len(xs)
    q = stats.norm.ppf(p)
    h = n ** (-1 / 3) * stats.norm.ppf(0.975) ** (2 / 3) \
        * (1.5 * stats.norm.pdf(q) ** 2 / (2 * q ** 2 + 1)) ** (1 / 3)
    lo, hi = max(p - h, 1 / (n + 1)), min(p + h, n / (n + 1))
    return np.sqrt(p * (1 - p) / n) * (var_est(xs, hi) - var_est(xs, lo)) / (hi - lo)


def var_se_paper_rule(xs, p, min_share=0.10):
    n = len(xs)
    t0 = var_est(xs, p)
    iqr = np.subtract(*np.percentile(xs, [75, 25]))
    h = 0.9 * min(xs.std(ddof=1), iqr / 1.34) * n ** (-0.2)
    k = int(np.ceil(min_share * n)) - 1
    h = max(h, np.partition(np.abs(xs - t0), k)[k])
    f = np.mean(np.exp(-0.5 * ((t0 - xs) / h) ** 2)) / (h * np.sqrt(2 * np.pi))
    return np.sqrt(p * (1 - p) / n) / f


def expectile_est(xs, delta):
    g = lambda c: delta * np.mean(np.maximum(xs - c, 0)) - (1 - delta) * np.mean(np.maximum(c - xs, 0))
    return brentq(g, xs[0], xs[-1], xtol=1e-12)


def expectile_se(xs, delta, t0):
    I = np.where(xs >= t0, delta * (xs - t0), -(1 - delta) * (t0 - xs))
    F = np.mean(xs <= t0)
    return np.sqrt(np.mean(I ** 2) / (delta * (1 - F) + (1 - delta) * F) ** 2 / len(xs))


def estimate(name, xs, p):
    if name == "VaR":
        return var_est(xs, p)
    if name == "Expectile":
        return expectile_est(xs, p)
    return e_M(xs, DIST[name], p)


def estimate_and_se(name, xs, p):
    """Estimate and asymptotic s.e. (VaR: Hall-Sheather), for a SORTED sample."""
    if name == "VaR":
        return var_est(xs, p), var_se_hall_sheather(xs, p)
    if name == "Expectile":
        t0 = expectile_est(xs, p)
        return t0, expectile_se(xs, p, t0)
    return e_M(xs, DIST[name], p), se_eM(xs, DIST[name], p)


def match(name, xs, target):
    """Parameter at which the measure equals the target capital."""
    if name == "VaR":
        return float(np.interp(target, xs, positions(len(xs))))
    if name == "ES":
        return brentq(lambda t: e_M(xs, d_ES, t) - target, 0.01, len(xs) / (len(xs) + 1) - 1e-9)
    if name == "Extremile":
        return brentq(lambda t: e_M(xs, d_extremile, t) - target, 0.5, 0.999999, xtol=1e-12)
    return brentq(lambda d: expectile_est(xs, d) - target, 0.5, 1 - 1e-10, xtol=1e-12)


def reliable(name, xs, p, value):
    """One rule for all four measures: >= MIN_TAIL_OBS observations above the estimate."""
    return int(np.sum(xs > value)) >= MIN_TAIL_OBS


# ======================================================================
# PART 1 - DATA AND OVERVIEW
# ======================================================================
CRISES = [("2000-03-24", "2002-10-09", "dot-com"), ("2007-10-09", "2009-03-09", "financial crisis"),
          ("2020-02-19", "2020-03-23", "COVID"), ("2025-04-02", "2025-04-08", "tariffs")]


def shade(ax, labels=False):
    for a, b, name in CRISES:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=VU_PINK, alpha=0.12, lw=0)
        if labels:
            ax.text(pd.Timestamp(a), 1.02, name, transform=ax.get_xaxis_transform(),
                    fontsize=8.5, color=VU_BURGUNDY, va="bottom")


def part1():
    if not CSV.exists():
        raise SystemExit(f"{CSV.name} not found - run the download script first.")
    data = pd.read_csv(CSV, parse_dates=["date"], index_col="date")
    loss = (-100 * np.log(data["close"]).diff()).dropna().rename("loss")
    global PERIOD
    PERIOD = f"{loss.index[0].year}--{loss.index[-1]:%Y-%m}"
    banner("PART 1 - DATA: S&P 500 daily losses in % (positive = the index fell)")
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
    latex_table(summary, "fin_data_summary.tex", f"S\\&P 500 daily losses, {PERIOD}",
                "tab:fin-data")

    vol = loss.rolling(21).std()
    fig, axes = plt.subplots(4, 1, figsize=(11, 13))
    ax = axes[0]
    ax.plot(data.index, data["close"], color=VU_BURGUNDY, lw=1.2)
    ax.set_yscale("log"); shade(ax, labels=True)
    ax.set_title("1. S&P 500 closing price (log scale)", loc="left", fontweight="bold", pad=18)
    ax.set_ylabel("Index level")
    ax = axes[1]
    ax.plot(loss.index, loss, color=VU_DARK_GREY, lw=0.4); shade(ax)
    ax.set_title("2. Daily loss in % (positive = the index fell)", loc="left", fontweight="bold")
    ax.set_ylabel("Loss (%)")
    ax = axes[2]
    ax.plot(vol.index, vol, color=VU_BURGUNDY, lw=1.0); shade(ax)
    ax.set_title("3. 21-day rolling standard deviation of the losses", loc="left",
                 fontweight="bold")
    ax.set_ylabel("Std. dev. (%)")
    ax = axes[3]
    bins = np.linspace(loss.min(), loss.max(), 120)
    ax.hist(loss, bins=bins, density=True, color=VU_BURGUNDY, alpha=0.75, label="daily losses")
    xs = np.linspace(loss.min(), loss.max(), 400)
    ax.plot(xs, stats.norm.pdf(xs, loss.mean(), loss.std()), color=VU_DARK_GREY, ls="--",
            lw=1.8, label="normal, same mean and s.d.")
    ax.set_yscale("log"); ax.set_ylim(1e-5, 1)
    ax.set_title("4. Distribution of daily losses (log scale)", loc="left", fontweight="bold")
    ax.set_xlabel("Loss (%)"); ax.set_ylabel("Density (log scale)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "fin_overview")
    return loss


# ======================================================================
# PART 2 - GARCH(1,1) WITH STUDENT-t INNOVATIONS
# ======================================================================
def part2(loss):
    banner("PART 2 - AR(1)-GARCH(1,1) with Student-t innovations")
    model = arch_model(loss.values, mean="AR", lags=1, vol="GARCH", p=1, q=1, dist="t",
                       rescale=False)
    res = model.fit(disp="off")
    par, se = res.params, res.std_err
    names = {"Const": "c (constant)", "y[1]": "phi (AR(1))", "omega": "omega",
             "alpha[1]": "alpha (ARCH)", "beta[1]": "beta (GARCH)",
             "nu": "nu (t degrees of freedom)"}
    tab = pd.DataFrame({"Parameter": [names[k] for k in par.index],
                        "Estimate": [f"{v:.4f}" for v in par.values],
                        "Std. error": [f"{v:.4f}" for v in se.values],
                        "t-statistic": [f"{v:.1f}" for v in (par / se).values]})
    print(tab.to_string(index=False))
    persistence = par["alpha[1]"] + par["beta[1]"]
    half_life = np.log(0.5) / np.log(persistence)
    print(f"persistence alpha + beta = {persistence:.4f} "
          f"(half-life of a volatility shock: {half_life:.0f} days)")
    print(f"log-likelihood {res.loglikelihood:.1f}, AIC {res.aic:.1f}, BIC {res.bic:.1f}")
    latex_table(tab, "fin_garch_params.tex",
                "AR(1)-GARCH(1,1) with Student-$t$ innovations fitted to S\\&P 500 daily losses",
                "tab:fin-garch")
    # the first day has no previous loss for the AR(1) term: drop it
    z = pd.Series(res.std_resid, index=loss.index, name="z").dropna()
    sigma = pd.Series(res.conditional_volatility, index=loss.index, name="sigma").loc[z.index]
    pd.concat([loss.loc[z.index], sigma, z], axis=1).to_csv(OUT / "sp500_garch_residuals.csv")
    print("saved sp500_garch_residuals.csv (loss, sigma, standardised residual z)")
    return z, sigma, par


# ======================================================================
# PART 3 - DIAGNOSTIC TESTS
# ======================================================================
def hill(x_desc, k):
    return 1.0 / (np.mean(np.log(x_desc[:k])) - np.log(x_desc[k]))


def part3(loss, z, sigma, nu):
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
    latex_table(lb_tab, "fin_ljungbox.tex", "Ljung--Box tests before and after GARCH filtering",
                "tab:fin-lb")
    latex_table(arch_tab, "fin_archlm.tex", "ARCH-LM tests before and after GARCH filtering",
                "tab:fin-arch")

    # Hill estimator of the loss tail of Z (positive residuals = large losses)
    zpos = np.sort(z[z > 0].values)[::-1]
    ks = np.arange(20, 801, 5)
    hills = np.array([hill(zpos, k) for k in ks])
    pick = [50, 100, 200, 300, 500]
    print("\nHill tail index of the loss tail of Z: " +
          ", ".join(f"k = {k}: {hill(zpos, k):.2f}" for k in pick))
    print(f"for comparison: Student-t fitted in the GARCH, nu = {nu:.2f} (tail index = nu)")
    hill_tab = pd.DataFrame({"k (largest residuals)": pick,
                             "Hill estimate": [f"{hill(zpos, k):.2f}" for k in pick]})
    latex_table(hill_tab, "fin_hill.tex", "Hill estimates of the tail index of the "
                "standardised residuals", "tab:fin-hill")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ks, hills, color=VU_BURGUNDY)
    ax.axhline(nu, color=VU_DARK_GREY, ls="--", lw=1.2,
               label=f"Student-t of the GARCH fit: nu = {nu:.1f}")
    ax.axhline(2, color=VU_PINK, ls=":", lw=1.2, label="finite-variance boundary (2)")
    ax.set_xlabel("Number k of largest residuals used")
    ax.set_ylabel("Hill estimate of the tail index")
    ax.legend()
    title(ax, "Tail index of the GARCH residuals (loss tail)")
    fig.tight_layout()
    save(fig, "fin_hill")

    # diagnostic figure: volatility, residuals, ACFs, QQ
    def acf(x, lags=30):
        x = np.asarray(x) - np.mean(x)
        return np.array([np.corrcoef(x[:-k], x[k:])[0, 1] for k in range(1, lags + 1)])
    band = 1.96 / np.sqrt(len(z))
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    ax = axes[0, 0]
    ax.plot(sigma.index, sigma, color=VU_BURGUNDY, lw=0.8); shade(ax)
    ax.set_title("GARCH volatility sigma_t (%)", loc="left", fontweight="bold")
    ax = axes[0, 1]
    ax.plot(z.index, z, color=VU_DARK_GREY, lw=0.35); shade(ax)
    ax.set_title("Standardised residuals Z_t", loc="left", fontweight="bold")
    for j, (lab, raw, filt) in enumerate((("losses", loss, z), ("squared losses", loss ** 2, z ** 2))):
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
    title(fig, "AR(1)-GARCH(1,1)-t filtering: diagnostics")
    fig.tight_layout()
    save(fig, "fin_garch_diagnostics")


# ======================================================================
# PART 4 - MATCHED-CAPITAL SWEEP ON Z (full sample)
# ======================================================================
def part4(z):
    xs = np.sort(z.values)
    n = len(xs)
    banner(f"PART 4 - MATCHED CAPITAL ON THE RESIDUALS (n = {n}), B = {B} bootstrap resamples")
    boot = np.sort(xs[rng.integers(0, n, (B, n))], axis=1)
    rows = []
    for lev in SWEEP_LEVELS:
        C = e_M(xs, d_ES, lev)
        for m in MEASURES:
            p = lev if m == "ES" else match(m, xs, C)
            est, se = estimate_and_se(m, xs, p)
            se_paper = var_se_paper_rule(xs, p) if m == "VaR" else np.nan
            b = np.array([estimate(m, s, p) for s in boot])
            lo, hi = np.percentile(b, [2.5, 97.5])
            rows.append(dict(level=lev, capital=C, measure=m, param=p,
                             rel_width_formula=2 * Z95 * se / C,
                             rel_width_var_paper_rule=2 * Z95 * se_paper / C,
                             rel_width_boot=(hi - lo) / C,
                             reliable=reliable(m, xs, p, est)))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "fin_sweep.csv", index=False)
    show = res[res.level.isin([0.80, 0.90, 0.95, 0.975, 0.99])]
    tab = show.pivot(index="level", columns="measure", values="rel_width_formula")[MEASURES]
    tab.insert(0, "capital", show.groupby("level").capital.first())
    print("MAIN: asymptotic-formula relative width at matched capital "
          "(VaR: Hall-Sheather; capital in units of sigma_t):")
    print(tab.map(lambda v: f"{v:.3f}").to_string())
    boot = show.pivot(index="level", columns="measure", values="rel_width_boot")[MEASURES]
    print("\nCHECK: bootstrap relative width:")
    print(boot.map(lambda v: f"{v:.3f}").to_string())
    ratio = show.assign(r=show.rel_width_formula / show.rel_width_boot).pivot(
        index="level", columns="measure", values="r")[MEASURES]
    print("\nformula / bootstrap width (VaR: Hall-Sheather):")
    print(ratio.map(lambda v: f"{v:.2f}").to_string())
    allr = (res.rel_width_formula / res.rel_width_boot).groupby(res.measure)
    print("over all 39 levels, formula / bootstrap: " + ", ".join(
        f"{m} {allr.min()[m]:.2f}-{allr.max()[m]:.2f}" for m in MEASURES))
    chk = boot.reset_index()
    chk.columns = ["ES level"] + MEASURES
    for m in MEASURES:
        chk[m] = [f"{b:.1%} ({r:.2f})" for b, r in zip(boot[m], ratio[m])]
    latex_table(chk, "fin_sweep_check.tex", "Bootstrap relative width of the 95\\% interval "
                "(in brackets: formula width / bootstrap width), GARCH residuals of S\\&P 500 "
                "losses", "tab:fin-sweep-check", fmt={"ES level": lambda v: f"{v:g}"})
    vp = show[show.measure == "VaR"].set_index("level")
    print("\nVaR formula with the paper's density rule / bootstrap: " +
          ", ".join(f"ES-{l * 100:g}: {r:.2f}" for l, r in
                    (vp.rel_width_var_paper_rule / vp.rel_width_boot).items()))
    out = tab.reset_index()
    out.columns = ["ES level", "Capital"] + MEASURES
    latex_table(out, "fin_sweep.tex", "Relative width of the asymptotic 95\\% interval at "
                "equal capital (VaR: Hall--Sheather), GARCH residuals of S\\&P 500 losses",
                "tab:fin-sweep",
                fmt={**{m: (lambda v: f"{v:.1%}") for m in MEASURES},
                     "Capital": lambda v: f"{v:.2f}", "ES level": lambda v: f"{v:g}"})
    figure_sweep(res, n)
    return xs, res


OWN_TICKS = {"VaR": [0.94, 0.96, 0.97, 0.98, 0.99, 0.995],
             "ES": [0.80, 0.85, 0.90, 0.95, 0.975, 0.99],
             "Extremile": [0.90, 0.95, 0.97, 0.98, 0.99, 0.995],
             "Expectile": [0.97, 0.98, 0.99, 0.995, 0.998]}


def spread_ticks(candidates, cap_v, par_v, min_gap):
    chosen, last = [], -np.inf
    for t in candidates:
        if par_v.min() <= t <= par_v.max():
            c = np.interp(t, par_v, cap_v)
            if c - last >= min_gap:
                chosen.append(t)
                last = c
    return chosen


def figure_sweep(res, n):
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))
    axes = axes.ravel()
    for ax in axes[1:5]:
        ax.sharex(axes[0]); ax.sharey(axes[0])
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
        top = ax.secondary_xaxis("top", functions=(
            lambda c, cv=s.capital.values, pv=s.param.values: np.interp(c, cv, pv),
            lambda p, cv=s.capital.values, pv=s.param.values: np.interp(p, pv, cv)))
        ticks = spread_ticks(OWN_TICKS[m], s.capital.values, s.param.values, min_gap=0.25)
        top.set_xticks(ticks)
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
                 f"n = {n} days, {PERIOD.replace('--', ' to ')}.\n\n"
                 "Bottom axis: capital for one day, in units of\n"
                 "that day's volatility; capital = mu + sigma_t x value.\n"
                 "All four measures are tuned to this capital;\n"
                 "the top axis shows each measure's own level.\n\n"
                 "Vertical axis: relative width of the asymptotic\n"
                 "95% interval (VaR: Hall-Sheather). Lower = more\n"
                 "precise. Dotted: bootstrap width, as a check.",
                 transform=axes[5].transAxes, va="top", fontsize=9.5, linespacing=1.35)
    title(fig, f"Statistical price at equal capital, S&P 500 GARCH residuals (n = {n})")
    fig.tight_layout()
    save(fig, "fin_sweep_bootstrap")


# ======================================================================
# PART 5 - BASEL PAIR
# ======================================================================
def part5(xs):
    n = len(xs)
    banner("PART 5 - BASEL PAIR: VaR-99 (Basel II) vs ES-97.5 (FRTB)")
    v, sv = estimate_and_se("VaR", xs, 0.99)
    e, se_ = estimate_and_se("ES", xs, 0.975)
    boot = np.sort(xs[rng.integers(0, n, (B, n))], axis=1)
    bv = np.array([var_est(s, 0.99) for s in boot])
    be = np.array([e_M(s, d_ES, 0.975) for s in boot])
    rows = [["VaR-99", f"{v:.3f}", f"{2 * Z95 * sv / v:.1%}",
             f"{(np.percentile(bv, 97.5) - np.percentile(bv, 2.5)) / v:.1%}", f"{int(np.sum(xs > v))}"],
            ["ES-97.5", f"{e:.3f}", f"{2 * Z95 * se_ / e:.1%}",
             f"{(np.percentile(be, 97.5) - np.percentile(be, 2.5)) / e:.1%}",
             f"{int(np.sum(positions(n) > 0.975))}"]]
    tab = pd.DataFrame(rows, columns=["Measure", "Value (units of sigma)", "Rel. width (formula)",
                                      "Rel. width (bootstrap)", "Observations in the tail"])
    print(tab.to_string(index=False))
    print(f"ES-97.5 / VaR-99 = {e / v:.3f}  (the Basel committee chose ES-97.5 to be close to VaR-99)")
    t_match = match("ES", xs, v)
    print(f"matched capital: ES at tau = {t_match:.4f} equals VaR-99")
    latex_table(tab, "fin_basel.tex", "Basel pair on the GARCH residuals of S\\&P 500 losses",
                "tab:fin-basel")


# ======================================================================
# PART 6 - REGULATORY SAMPLE SIZES: RANDOM SUBSAMPLES OF Z
# ======================================================================
def part6(xs):
    N = len(xs)
    banner(f"PART 6 - SUBSAMPLES OF SIZE {SUB_NS} ({R_SUB} each), reference = full sample")
    ref = {}
    for lev in SUB_LEVELS:
        C = e_M(xs, d_ES, lev)
        ref[lev] = (C, {m: (lev if m == "ES" else match(m, xs, C)) for m in MEASURES})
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
    pd.DataFrame(raw, columns=["n", "level", "measure", "ratio"]).to_csv(
        OUT / "fin_subsamples_raw.csv", index=False)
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
        columns={"measure": "Measure"}), "fin_subsamples.tex",
        "Precision and interval coverage in subsamples of the GARCH residuals",
        "tab:fin-sub")
    figure_subsamples(pd.DataFrame(raw, columns=["n", "level", "measure", "ratio"]), res)


def figure_subsamples(raw, res, levels=(0.90, 0.975)):
    fig, axes = plt.subplots(len(levels), len(SUB_NS), figsize=(4.2 * len(SUB_NS), 3.8 * len(levels)),
                             squeeze=False)
    for i, lev in enumerate(levels):
        for j, n in enumerate(SUB_NS):
            ax = axes[i, j]
            data = [raw[(raw.n == n) & (raw.level == lev) & (raw.measure == m)].ratio for m in MEASURES]
            bp = ax.boxplot(data, whis=(2.5, 97.5), showfliers=False, patch_artist=True, widths=0.6,
                            medianprops=dict(color="white", lw=2))
            for k, m in enumerate(MEASURES):
                bp["boxes"][k].set(facecolor=LOOK[m]["color"], edgecolor=LOOK[m]["color"])
                for part in ("whiskers", "caps"):
                    for line in bp[part][2 * k:2 * k + 2]:
                        line.set(color=LOOK[m]["color"], lw=1.5)
            ax.axhline(1, color=VU_DARK_GREY, ls="--", lw=1)
            ax.set_xticks(range(1, 5)); ax.set_xticklabels(MEASURES, fontsize=9)
            ax.grid(axis="x", visible=False)
            obs = res[(res.n == n) & (res.level == lev)].obs_above.iloc[0]
            ax.set_title(f"n = {n}, capital = ES-{lev * 100:g}  (~{obs:.0f} obs. above)",
                         loc="left", fontweight="bold", fontsize=10)
            if j == 0:
                ax.set_ylabel("Estimate / full-sample capital")
    fig.text(0.5, -0.03, f"Each box: {R_SUB} random subsamples of the GARCH residuals; whiskers = "
             "middle 95%. n = 250 is the Basel one-year window.", ha="center", fontsize=9)
    title(fig, "Precision at regulatory sample sizes (S&P 500 GARCH residuals)")
    fig.tight_layout()
    save(fig, "fin_subsamples")


# ======================================================================
# RUN
# ======================================================================
if __name__ == "__main__":
    loss = part1()
    z, sigma, par = part2(loss)
    part3(loss, z, sigma, par["nu"])
    xs, sweep = part4(z)
    part5(xs)
    part6(xs)
    banner(f"DONE - figures and tables saved in {OUT}")
    if SHOW_FIGURE_WINDOWS:
        plt.show()