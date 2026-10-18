"""
ROBUSTNESS CHECKS - four checks on the results of the three main scripts
=======================================================================
Needs the outputs of the main scripts in the same folder:
  capital_sweep.csv (Master_thesis_code.py), sim_grid.csv and sim_bootstrap.csv
  (simulation.py), and the data files events-US-1980-2024-Q4.csv and
  sp500_daily_2000_2026Q3.csv. The main scripts themselves are not changed.

CHECK 1  Bootstrap vs true width. In the simulation the true width is known, so
         the ratio  bootstrap width / true width  shows how much the bootstrap
         understates each measure. Applied to the storm bootstrap widths it gives
         a rough corrected storm table.            -> rob_bootstrap_bias.tex, rob_storm_corrected.tex
CHECK 2  Hill estimates of the tail index with 95% confidence bands,
         alpha_hat * (1 +- 1.96 / sqrt(k)), for the storms and for the S&P 500
         GARCH residuals (loss tail).              -> rob_hill.pdf/.png, rob_hill.tex
CHECK 3  VaR with three definitions of the empirical quantile: interpolated at
         i/(n+1) (used in the thesis), interpolated type 7 (default in R/numpy) and
         the step function X_(ceil(p(n+1))) of the paper. True widths on Pareto
         samples, bootstrap widths on the storms.  -> rob_quantile_def.tex, rob_quantile_def_storms.tex
CHECK 4  GARCH(1,1) vs GJR-GARCH(1,1) (leverage effect: losses may raise volatility
         more than gains). Sign-bias test, BIC, and the matched-capital bootstrap
         widths of the four measures for both models (B = 5000, same seed as
         financial_analysis.py, so the GARCH column reproduces fin_sweep.csv).
                                                   -> rob_gjr_params.tex, rob_gjr_widths.tex

Requirements: pip install numpy pandas scipy matplotlib arch statsmodels
Runtime: about 10-15 minutes (Check 4 is the slow part).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from arch import arch_model

# estimators, style, figure and table helpers: same as in the financial chapter
import financial_analysis as fa
from financial_analysis import (save, title, latex_table, banner, e_M, d_ES, match,
                                estimate, MEASURES, VU_BURGUNDY, VU_PINK, VU_DARK_GREY,
                                VU_MID_GREY)

HERE = Path(__file__).parent
STORM_CSV = HERE / "events-US-1980-2024-Q4.csv"
B = 5000                      # bootstrap resamples (Checks 3 and 4)
R_QDEF = 2000                 # Pareto samples per setting (Check 3)
REPORT_LEVELS = [0.80, 0.90, 0.95, 0.975, 0.99]


def load_storms():
    df = pd.read_csv(STORM_CSV, skiprows=2)
    df = df[(df["Begin Date"] // 10000 <= 2024) & (df["Disaster"] == "Severe Storm")]
    return np.sort(df["CPI-Adjusted Cost"].to_numpy() / 1000)       # $bn, 2024


def load_sp500_losses():
    data = pd.read_csv(fa.CSV, parse_dates=["date"], index_col="date")
    return (-100 * np.log(data["close"]).diff()).dropna().rename("loss")


def escape_tex(path):
    """latex_table escapes % and _ only; $6.9bn and S&P also need escaping in LaTeX."""
    f = HERE / path
    f.write_text(f.read_text().replace("$", r"\$").replace("S&P", r"S\&P"))


def pct(v):
    return "--" if pd.isna(v) else f"{v:.0%}"


# ======================================================================
# CHECK 1 - BOOTSTRAP VS TRUE WIDTH
# ======================================================================
def check1():
    banner("CHECK 1 - BOOTSTRAP WIDTH / TRUE WIDTH (simulation, Part C vs Part B)")
    boot = pd.read_csv(HERE / "sim_bootstrap.csv")
    grid = pd.read_csv(HERE / "sim_grid.csv")
    m = boot.merge(grid[["alpha", "n", "level", "measure", "true_rel_width"]],
                   on=["alpha", "n", "level", "measure"])
    m["ratio"] = m.boot_rel_width / m.true_rel_width
    tab = m.pivot_table(index=["alpha", "n", "level"], columns="measure",
                        values="ratio")[MEASURES]
    cov = m.pivot_table(index=["alpha", "n", "level"], columns="measure",
                        values="boot_coverage")[MEASURES]
    print("ratio bootstrap / true width (1 = correct, < 1 = too narrow):")
    print(tab.round(2).to_string())
    out = tab.reset_index()
    out.insert(0, "Setting", [f"a = {a:g}, n = {int(n)}, ES-{l * 100:g}"
                              for a, n, l in zip(out.alpha, out.n, out.level)])
    cells = out[["Setting"]].copy()
    for meas in MEASURES:
        cells[meas] = [f"{r:.2f} ({c:.0%})" for r, c in
                       zip(out[meas], cov.reset_index()[meas])]
    latex_table(cells, "rob_bootstrap_bias.tex",
                "Bootstrap width divided by the true width (bootstrap coverage in "
                "brackets), Pareto samples, equal capital", "tab:rob-boot-bias")

    # rough correction of the storm table with the closest setting (a = 2.5, n = 200)
    sweep = pd.read_csv(HERE / "capital_sweep.csv")
    rows = []
    for lev in (0.90, 0.95):
        s = sweep[np.isclose(sweep.level, lev)].set_index("measure")
        for a in (2.5, 3.0):
            r = tab.loc[(a, 200, lev)]
            row = {"Capital": f"ES-{lev * 100:g} (${s.capital.iloc[0]:.1f}bn)",
                   "Correction with": f"a = {a:g}, n = 200"}
            for meas in MEASURES:
                w = s.loc[meas, "rel_width_boot"]
                ok = bool(s.loc[meas, "reliable"])
                row[meas] = (f"{w:.0%} -> {w / r[meas]:.0%}" if ok else "--")
            rows.append(row)
    corr = pd.DataFrame(rows)
    print("\nstorm bootstrap width -> width corrected by the simulated ratio:")
    print(corr.to_string(index=False))
    latex_table(corr, "rob_storm_corrected.tex",
                "Storm bootstrap widths and the same widths divided by the simulated "
                "ratio bootstrap/true width (rough correction)", "tab:rob-storm-corr")
    escape_tex("rob_storm_corrected.tex")
    return tab


# ======================================================================
# CHECK 2 - HILL ESTIMATES WITH CONFIDENCE BANDS
# ======================================================================
def hill_curve(x, ks):
    xd = np.sort(x)[::-1]
    return np.array([1.0 / (np.mean(np.log(xd[:k])) - np.log(xd[k])) for k in ks])


def check2(storms, z_loss_tail, n_z):
    banner("CHECK 2 - HILL ESTIMATES WITH 95% CONFIDENCE BANDS")
    sets = [("Severe storms", storms, np.arange(10, 151), len(storms)),
            ("S&P 500 GARCH residuals, loss tail", z_loss_tail, np.arange(20, 801, 5), n_z)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    rows = []
    for ax, (name, x, ks, n) in zip(axes, sets):
        h = hill_curve(x, ks)
        lo, hi = h * (1 - 1.96 / np.sqrt(ks)), h * (1 + 1.96 / np.sqrt(ks))
        ax.fill_between(ks, lo, hi, color=VU_PINK, alpha=0.18, lw=0,
                        label="95% confidence band")
        ax.plot(ks, h, color=VU_BURGUNDY, label="Hill estimate")
        ax.axhline(2, color=VU_DARK_GREY, ls=":", lw=1.3,
                   label="finite-variance boundary (2)")
        ax.set_xlabel("Number k of largest observations used")
        ax.set_ylabel("Tail index")
        ax.set_title(f"{name}, n = {n}", loc="left", fontweight="bold", fontsize=10)
        ax.set_ylim(0, max(6.5, np.nanmax(hi[: len(ks) // 2]) * 1.05))
        ax.legend(fontsize=8.5, loc="upper right")
        for k in ((20, 40, 60, 100) if len(x) < 1000 else (50, 100, 200, 400)):
            i = int(np.where(ks == k)[0][0])
            rows.append(dict(Data=name, k=k, Hill=f"{h[i]:.2f}",
                             **{"95% interval": f"[{lo[i]:.2f}, {hi[i]:.2f}]"}))
    title(fig, "Tail index: Hill estimates with 95% confidence bands")
    fig.tight_layout()
    save(fig, "rob_hill")
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    latex_table(tab, "rob_hill.tex", "Hill estimates of the tail index with 95\\% "
                "confidence intervals", "tab:rob-hill")
    escape_tex("rob_hill.tex")


# ======================================================================
# CHECK 3 - THREE DEFINITIONS OF THE EMPIRICAL QUANTILE
# ======================================================================
def quantiles(xs, p):
    """xs: sorted samples in rows. Returns the three quantile definitions."""
    n = xs.shape[-1]

    def interp_at(h):                       # h = 1-based fractional order
        h = np.clip(h, 1, n)
        k = np.floor(h).astype(int)
        k1 = np.minimum(k + 1, n)
        return xs[..., k - 1] + (h - k) * (xs[..., k1 - 1] - xs[..., k - 1])
    step = xs[..., min(max(int(np.ceil(p * (n + 1))), 1), n) - 1]
    return {"interpolated, i/(n+1)": interp_at(p * (n + 1)),
            "type 7 (R, numpy)": interp_at((n - 1) * p + 1),
            "step (paper)": step}


def check3(storms):
    banner("CHECK 3 - VaR WITH THREE DEFINITIONS OF THE EMPIRICAL QUANTILE")
    rows = []
    for a in (2.5, 4.0):
        for n in (200, 1000, 5000):
            rng = np.random.default_rng([int(a * 10), n, 31])
            for lev in (0.90, 0.95, 0.975):
                C = a / (a - 1) * (1 - lev) ** (-1 / a)           # true ES at lev
                p = 1 - C ** (-a)                                  # VaR level for C
                est = {k: [] for k in quantiles(np.zeros((1, n)), p)}
                for start in range(0, R_QDEF, max(1, 2_000_000 // n)):
                    m_ = min(max(1, 2_000_000 // n), R_QDEF - start)
                    xs = np.sort((1 - rng.random((m_, n))) ** (-1 / a), axis=1)
                    for k, v in quantiles(xs, p).items():
                        est[k].append(v)
                row = {"Setting": f"a = {a:g}, n = {n}, ES-{lev * 100:g}",
                       "Obs. above C": f"{n * (1 - p):.0f}"}
                for k, v in est.items():
                    v = np.concatenate(v)
                    row[k] = np.subtract(*np.percentile(v, [97.5, 2.5])) / C
                rows.append(row)
    tab = pd.DataFrame(rows)
    show = tab.copy()
    for k in list(quantiles(np.zeros((1, 2)), 0.5)):
        show[k] = show[k].map(pct)
    print("true relative width of VaR (Pareto, equal capital):")
    print(show.to_string(index=False))
    latex_table(show, "rob_quantile_def.tex", "True relative width of VaR at equal "
                "capital for three definitions of the empirical quantile, Pareto "
                "samples", "tab:rob-qdef")

    # storms: bootstrap width of VaR at the matched levels of the storm sweep
    sweep = pd.read_csv(HERE / "capital_sweep.csv")
    n = len(storms)
    boot = np.sort(storms[np.random.default_rng(7).integers(0, n, (B, n))], axis=1)
    rows = []
    for lev in (0.50, 0.80, 0.85):
        s = sweep[np.isclose(sweep.level, lev) & (sweep.measure == "VaR")].iloc[0]
        row = {"Capital": f"ES-{lev * 100:g} (${s.capital:.2f}bn)",
               "VaR level p": f"{s.param:.3f}",
               "Obs. above C": int(np.sum(storms > s.capital))}
        for k, v in quantiles(boot, s.param).items():
            row[k] = pct(np.subtract(*np.percentile(v, [97.5, 2.5])) / s.capital)
        rows.append(row)
    st = pd.DataFrame(rows)
    print("\nstorms, bootstrap relative width of VaR (B = %d):" % B)
    print(st.to_string(index=False))
    latex_table(st, "rob_quantile_def_storms.tex", "Bootstrap relative width of VaR on "
                "the storm data for three definitions of the empirical quantile",
                "tab:rob-qdef-storms")
    escape_tex("rob_quantile_def_storms.tex")


# ======================================================================
# CHECK 4 - GARCH vs GJR-GARCH
# ======================================================================
def sign_bias_t(z):
    """Engle-Ng sign-bias test: regress Z_t^2 on 1{Z_{t-1} > 0} (a loss yesterday)."""
    z = np.asarray(z)
    y, s = z[1:] ** 2, (z[:-1] > 0).astype(float)
    X = np.column_stack([np.ones_like(s), s])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    se = np.sqrt(e @ e / (len(y) - 2) * np.linalg.inv(X.T @ X)[1, 1])
    return b[1] / se


def matched_widths(z):
    xs = np.sort(z)
    n = len(xs)
    rng = np.random.default_rng(2026)          # as in financial_analysis.py, Part 4
    boot = np.sort(xs[rng.integers(0, n, (B, n))], axis=1)
    out = {}
    for lev in REPORT_LEVELS:
        C = e_M(xs, d_ES, lev)
        for m in MEASURES:
            p = lev if m == "ES" else match(m, xs, C)
            b = np.array([estimate(m, s, p) for s in boot])
            out[(lev, m)] = np.subtract(*np.percentile(b, [97.5, 2.5])) / C
    return out


def check4(loss):
    banner(f"CHECK 4 - GARCH(1,1) vs GJR-GARCH(1,1), Student-t, B = {B}")
    fits, widths, prow = {}, {}, []
    for name, o in (("GARCH(1,1)", 0), ("GJR-GARCH(1,1)", 1)):
        res = arch_model(loss.values, mean="AR", lags=1, vol="GARCH", p=1, o=o, q=1,
                         dist="t", rescale=False).fit(disp="off")
        z = pd.Series(res.std_resid).dropna().to_numpy()
        par = res.params
        # losses are positive here, so arch's gamma (on negative shocks) acts on GAINS:
        # ARCH effect of a loss = alpha, of a gain = alpha + gamma
        a_loss = par["alpha[1]"]
        a_gain = par["alpha[1]"] + (par["gamma[1]"] if o else 0.0)
        prow.append({"Model": name, "ARCH effect of a loss": f"{a_loss:.3f}",
                     "ARCH effect of a gain": f"{a_gain:.3f}",
                     "beta": f"{par['beta[1]']:.3f}", "nu": f"{par['nu']:.2f}",
                     "BIC": f"{res.bic:.0f}", "Sign-bias t": f"{sign_bias_t(z):.2f}"})
        print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in prow[-1].items() if k != "Model"))
        fits[name] = z
        widths[name] = matched_widths(z)
    ptab = pd.DataFrame(prow)
    latex_table(ptab, "rob_gjr_params.tex", "GARCH(1,1) and GJR-GARCH(1,1) fitted to "
                "S\\&P 500 daily losses: asymmetry, fit and sign-bias test", "tab:rob-gjr-par")
    rows = []
    for lev in REPORT_LEVELS:
        row = {"Capital": f"ES-{lev * 100:g}"}
        for name in widths:
            w = [widths[name][(lev, m)] for m in MEASURES]
            best = int(np.argmin(w))
            row[name] = " / ".join((f"[{v * 100:.1f}]" if i == best else f"{v * 100:.1f}")
                                   for i, v in enumerate(w))
        rows.append(row)
    wtab = pd.DataFrame(rows)
    print("\nbootstrap relative width (%), VaR / ES / Extremile / Expectile, "
          "[best] in brackets:")
    print(wtab.to_string(index=False))
    latex_table(wtab, "rob_gjr_widths.tex", "Bootstrap relative width (\\%) at equal "
                "capital, VaR / ES / extremile / expectile, for GARCH and GJR-GARCH "
                "residuals; the most precise measure in brackets", "tab:rob-gjr-w")
    # check: the GARCH column must reproduce financial_analysis.py (fin_sweep.csv)
    ref = HERE / "fin_sweep.csv"
    if ref.exists():
        f = pd.read_csv(ref)
        diff = max(abs(f[np.isclose(f.level, lev) & (f.measure == m)].rel_width_boot.iloc[0]
                       - widths["GARCH(1,1)"][(lev, m)])
                   for lev in REPORT_LEVELS for m in MEASURES)
        print(f"largest difference to fin_sweep.csv: {diff:.2e} (should be ~0)")


# ======================================================================
if __name__ == "__main__":
    storms = load_storms()
    check1()
    loss = load_sp500_losses()
    z = pd.read_csv(HERE / "sp500_garch_residuals.csv")["z"].to_numpy()
    check2(storms, z[z > 0], len(z))
    check3(storms)
    check4(loss)
    banner(f"DONE - robustness figures and tables saved in {HERE}")
