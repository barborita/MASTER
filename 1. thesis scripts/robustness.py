"""
ROBUSTNESS CHECKS (thesis, Sections 5.2, 7.3 and 7.8; Appendices 1 and 3)
=========================================================================
Do the conclusions depend on choices made along the way? Four checks:

                                                                    thesis
  CHECK 1  Is the bootstrap interval wide enough in small samples?  (extra check)
           In the simulation the true width is known, so the ratio
           bootstrap width / true width can be computed. It is below 1 for
           ES, the extremile and the expectile when the tail is heavy.
  CHECK 2  Tail index: Hill estimates with 95% confidence intervals Table 15
           for the storms and the S&P 500 residuals.
  CHECK 3  Three common definitions of the empirical quantile:      Table 14
           do they change the width of the VaR interval?
  CHECK 4  Another volatility model, GJR-GARCH, in which a loss     Section 7.8,
           may raise volatility more than a gain (leverage effect)  Tables 26, 27

Needs the results of storm_analysis.py, financial_analysis.py and simulation.py.
Output (2. results/robustness): robustness_output.txt, rob_*.tex, and the figure
rob_hill (additional, not in the thesis). Run time: about 1 minute.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from financial_analysis import (REPORT_LEVELS, SEED, bootstrap_width, draw_resamples, fit_garch,
                                load_losses, relative_width)
from output_tools import (RESIDUALS_CSV, RESULTS, SIMULATION, VU_BURGUNDY, VU_DARK_GREY, VU_PINK,
                          apply_style, banner, figure_title, latex_table, log_to, save_figure)
from risk_measures import MEASURES, Z95, estimate, hill, match_level, observations_above
from storm_analysis import load_events, severe_storms

OUT = RESULTS / "robustness"
B = 5000                      # bootstrap resamples
R_QUANTILE = 2000             # simulated samples per setting in Check 3


def percent(v):
    """Share as a whole percentage; '--' if it is missing."""
    return "--" if pd.isna(v) else f"{v:.0%}"


# ======================================================================
# CHECK 1 - BOOTSTRAP VS TRUE WIDTH
# ======================================================================
def check1_bootstrap_width():
    """Divides the average bootstrap width by the true width from the simulation. A ratio
    below 1 means that the bootstrap interval is too narrow."""
    banner("CHECK 1 - BOOTSTRAP WIDTH / TRUE WIDTH (simulation, Part C vs Part B)")
    boot = pd.read_csv(SIMULATION / "sim_bootstrap.csv")
    grid = pd.read_csv(SIMULATION / "sim_grid.csv")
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
    latex_table(cells, OUT / "rob_bootstrap_bias.tex",
                "Bootstrap width divided by the true width (bootstrap coverage in "
                "brackets), Pareto samples, equal capital", "tab:rob-boot-bias")


# ======================================================================
# CHECK 2 - HILL ESTIMATES WITH CONFIDENCE BANDS
# ======================================================================
def check2_tail_index(storms, residuals):
    """Hill estimate for a range of k (number of largest losses used), with the
    approximate 95% interval  estimate * (1 +- 1.96 / sqrt(k)).
    Both samples are sorted; only their largest values are used."""
    banner("CHECK 2 - HILL ESTIMATES WITH 95% CONFIDENCE BANDS")
    sets = [("Severe storms", storms, np.arange(10, 151), len(storms)),
            ("S&P 500 GARCH residuals, loss tail", residuals, np.arange(20, 801, 5),
             len(residuals))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    rows = []
    for ax, (name, x, ks, n) in zip(axes, sets):
        h = np.array([hill(x, k) for k in ks])
        lo, hi = h * (1 - Z95 / np.sqrt(ks)), h * (1 + Z95 / np.sqrt(ks))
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
    figure_title(fig, "Tail index: Hill estimates with 95% confidence bands")
    fig.tight_layout()
    save_figure(fig, OUT, "rob_hill")
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    latex_table(tab, OUT / "rob_hill.tex", "Hill estimates of the tail index with 95\\% "
                "confidence intervals", "tab:rob-hill")


# ======================================================================
# CHECK 3 - THREE DEFINITIONS OF THE EMPIRICAL QUANTILE
# ======================================================================
def quantiles(xs, p):
    """The p-quantile by three definitions; xs = sorted samples in rows.
      interpolated, i/(n+1)   used in the thesis, same as var_estimate()
      type 7                  the default of R and numpy
      step                    one of the observations, X_(ceil(p(n+1))), as in the paper"""
    n = xs.shape[-1]

    def interp_at(h):
        """Value at the fractional position h (1 = smallest observation)."""
        h = np.clip(h, 1, n)
        k = np.floor(h).astype(int)
        k1 = np.minimum(k + 1, n)
        return xs[..., k - 1] + (h - k) * (xs[..., k1 - 1] - xs[..., k - 1])
    step = xs[..., min(max(int(np.ceil(p * (n + 1))), 1), n) - 1]
    return {"interpolated, i/(n+1)": interp_at(p * (n + 1)),
            "type 7 (R, numpy)": interp_at((n - 1) * p + 1),
            "step (paper)": step}


def check3_quantile_definitions(storms):
    """Width of the VaR interval with the three definitions of quantiles(): a) true width on
    Pareto samples, b) bootstrap width on the storm losses (Table 14)."""
    banner("CHECK 3 - VaR WITH THREE DEFINITIONS OF THE EMPIRICAL QUANTILE")

    # --- a) Pareto samples: true width of VaR at the capital C = true ES
    rows = []
    for a in (2.5, 4.0):
        for n in (200, 1000, 5000):
            rng = np.random.default_rng([int(a * 10), n, 31])
            for lev in (0.90, 0.95, 0.975):
                C = a / (a - 1) * (1 - lev) ** (-1 / a)           # true ES at lev
                p = 1 - C ** (-a)                                  # VaR level for C
                est = {k: [] for k in quantiles(np.zeros((1, n)), p)}
                for start in range(0, R_QUANTILE, max(1, 2_000_000 // n)):
                    m_ = min(max(1, 2_000_000 // n), R_QUANTILE - start)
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
        show[k] = show[k].map(percent)
    print("true relative width of VaR (Pareto, equal capital):")
    print(show.to_string(index=False))
    latex_table(show, OUT / "rob_quantile_def.tex", "True relative width of VaR at equal "
                "capital for three definitions of the empirical quantile, Pareto "
                "samples", "tab:rob-qdef")

    # --- b) storms: bootstrap width of VaR at the matched levels of the storm sweep
    sweep = pd.read_csv(RESULTS / "storms" / "capital_sweep.csv")
    n = len(storms)
    boot = np.sort(storms[np.random.default_rng(7).integers(0, n, (B, n))], axis=1)
    rows = []
    for lev in (0.50, 0.80, 0.85):
        s = sweep[np.isclose(sweep.level, lev) & (sweep.measure == "VaR")].iloc[0]
        row = {"Capital": f"ES-{lev * 100:g} (${s.capital:.2f}bn)",
               "VaR level p": f"{s.param:.3f}",
               "Obs. above C": observations_above(storms, s.capital)}
        for k, v in quantiles(boot, s.param).items():
            row[k] = percent(np.subtract(*np.percentile(v, [97.5, 2.5])) / s.capital)
        rows.append(row)
    st = pd.DataFrame(rows)
    print(f"\nstorms, bootstrap relative width of VaR (B = {B}):")
    print(st.to_string(index=False))
    latex_table(st, OUT / "rob_quantile_def_storms.tex", "Bootstrap relative width of VaR on "
                "the storm data for three definitions of the empirical quantile",
                "tab:rob-qdef-storms")


# ======================================================================
# CHECK 4 - GARCH vs GJR-GARCH
# ======================================================================
def sign_bias_t(z):
    """t-statistic of the sign-bias test of Engle & Ng (1993): regression of Z_t^2 on
    the indicator "yesterday was a loss" (Z_(t-1) > 0). A large value means that the
    model misses the leverage effect."""
    z = np.asarray(z)
    y, s = z[1:] ** 2, (z[:-1] > 0).astype(float)
    X = np.column_stack([np.ones_like(s), s])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    se = np.sqrt(e @ e / (len(y) - 2) * np.linalg.inv(X.T @ X)[1, 1])
    return b[1] / se


def widths_at_equal_capital(z):
    """Relative widths of all measures at equal capital for the residuals z, as in
    Part 4 of financial_analysis.py. Returns (asymptotic, bootstrap) dictionaries."""
    xs = np.sort(z)
    resamples = draw_resamples(xs, np.random.default_rng(SEED))      # same seed as there
    formula, boot = {}, {}
    for tau in REPORT_LEVELS:
        C = estimate("ES", xs, tau)
        for m in MEASURES:
            level = tau if m == "ES" else match_level(m, xs, C)
            formula[(tau, m)] = relative_width(m, xs, level, C)
            boot[(tau, m)] = bootstrap_width(m, resamples, level, C)
    return formula, boot


def check4_volatility_model(loss):
    """Fits GARCH and GJR-GARCH, compares the parameters and the fit (Table 26), and repeats
    the comparison at equal capital on the residuals of both models (Table 27)."""
    banner(f"CHECK 4 - GARCH(1,1) vs GJR-GARCH(1,1), Student-t, B = {B}")
    widths, fwidths, prow = {}, {}, []
    for name, leverage in (("GARCH(1,1)", False), ("GJR-GARCH(1,1)", True)):
        res = fit_garch(loss, leverage=leverage)
        z = pd.Series(res.std_resid).dropna().to_numpy()
        par = res.params
        # The package adds its extra term gamma to NEGATIVE shocks. Losses are positive
        # here, so gamma acts on gains: effect of a loss = alpha, of a gain = alpha + gamma
        a_loss = par["alpha[1]"]
        a_gain = par["alpha[1]"] + (par["gamma[1]"] if leverage else 0.0)
        prow.append({"Model": name, "ARCH effect of a loss": f"{a_loss:.3f}",
                     "ARCH effect of a gain": f"{a_gain:.3f}",
                     "beta": f"{par['beta[1]']:.3f}", "nu": f"{par['nu']:.2f}",
                     "BIC": f"{res.bic:.0f}", "Sign-bias t": f"{sign_bias_t(z):.2f}"})
        print(f"{name}: " + ", ".join(f"{k} {v}" for k, v in prow[-1].items() if k != "Model"))
        fwidths[name], widths[name] = widths_at_equal_capital(z)
    ptab = pd.DataFrame(prow)
    latex_table(ptab, OUT / "rob_gjr_params.tex", "GARCH(1,1) and GJR-GARCH(1,1) fitted to "
                "S\\&P 500 daily losses: asymmetry, fit and sign-bias test", "tab:rob-gjr-par")
    rows = []
    for lev in REPORT_LEVELS:
        row = {"Capital": f"ES-{lev * 100:g}"}
        for name in fwidths:
            w = [fwidths[name][(lev, m)] for m in MEASURES]
            best = int(np.argmin(w))
            row[name] = " / ".join((f"[{v * 100:.1f}]" if i == best else f"{v * 100:.1f}")
                                   for i, v in enumerate(w))
        rows.append(row)
    wtab = pd.DataFrame(rows)
    print("\nformula relative width (%), VaR / ES / Extremile / Expectile, "
          "[best] in brackets:")
    print(wtab.to_string(index=False))
    latex_table(wtab, OUT / "rob_gjr_widths.tex",
                "Asymptotic-formula relative width (\\%) at equal "
                "capital, VaR / ES / extremile / expectile, for GARCH and GJR-GARCH "
                "residuals; the most precise measure in brackets", "tab:rob-gjr-w")
    print("\ncheck - bootstrap relative width (%):")
    for lev in REPORT_LEVELS:
        print(f"  ES-{lev * 100:g}: " + "   ".join(
            f"{name}: " + " / ".join(f"{widths[name][(lev, m)] * 100:.1f}" for m in MEASURES)
            for name in widths))
    # check: the GARCH column must reproduce financial_analysis.py (fin_sweep.csv)
    ref = RESULTS / "sp500" / "fin_sweep.csv"
    if ref.exists():
        f = pd.read_csv(ref)
        diff = max(abs(f[np.isclose(f.level, lev) & (f.measure == m)].rel_width_boot.iloc[0]
                       - widths["GARCH(1,1)"][(lev, m)])
                   for lev in REPORT_LEVELS for m in MEASURES)
        print(f"largest difference to fin_sweep.csv: {diff:.2e} (should be ~0)")


# ======================================================================
# RUN EVERYTHING
# ======================================================================
def main():
    """Loads the data and runs the four checks."""
    apply_style(**{"lines.linewidth": 2.0})
    storms = severe_storms(load_events(last_year=2024, dollars=2024))
    residuals = np.sort(pd.read_csv(RESIDUALS_CSV)["z"].to_numpy())
    check1_bootstrap_width()
    check2_tail_index(storms, residuals)
    check3_quantile_definitions(storms)
    check4_volatility_model(load_losses())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with log_to(OUT / "robustness_output.txt"):
        main()
