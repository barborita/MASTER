"""
ROBUSTNESS CHECKS (thesis, Sections 5.2, 7.3 and 7.8; Appendices 1 and 3)

Do the conclusions depend on choices made along the way? Three checks:

                                                                    thesis
  CHECK 1  Tail index: Hill estimates with 95% confidence intervals Table 15
           for the storms and the S&P 500 residuals
  CHECK 2  Three common definitions of the empirical quantile:      Table 14
           do they change the width of the VaR interval?
  CHECK 3  Another volatility model, GJR-GARCH, in which a loss     Section 7.8,
           may raise volatility more than a gain (leverage effect)  Tables 26, 27

Needs the results of storm_analysis.py and financial_analysis.py.
Output: 2. results/robustness/robustness_output.txt. Run time: a few seconds.
"""

import numpy as np
import pandas as pd

from financial_analysis import fit_garch, load_losses, relative_width
from output_tools import RESIDUALS_CSV, RESULTS, heading, log_to
from risk_measures import MEASURES, Z95, estimate, hill, match_level, observations_above
from storm_analysis import load_events, severe_storms

OUT = RESULTS / "robustness"
B = 5000                      # bootstrap resamples in Check 2
GJR_LEVELS = [0.90, 0.975, 0.99]                 # ES levels shown in Table 27


# CHECK 1 - HILL ESTIMATES OF THE TAIL INDEX

def check1_tail_index(storms, residuals):
    """Hill estimate for several k (number of largest losses used), with the approximate
    95% interval  estimate * (1 +- 1.96 / sqrt(k)).
    Both samples are sorted; only their largest values are used."""
    heading("CHECK 1 - HILL ESTIMATES OF THE TAIL INDEX (Table 15)")
    rows = []
    for name, x, ks in (("severe storms", storms, (20, 40, 60, 100)),
                        ("S&P 500 GARCH residuals", residuals, (50, 100, 200, 400))):
        for k in ks:
            h = hill(x, k)
            lo, hi = h * (1 - Z95 / np.sqrt(k)), h * (1 + Z95 / np.sqrt(k))
            rows.append({"Data": name, "k": k, "Hill": f"{h:.2f}",
                         "95% interval": f"[{lo:.2f}, {hi:.2f}]"})
    print(pd.DataFrame(rows).to_string(index=False))


# CHECK 2 - THREE DEFINITIONS OF THE EMPIRICAL QUANTILE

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


def check2_quantile_definitions(storms):
    """Bootstrap width of the VaR interval on the storm losses with the three definitions of
    quantiles(), at the VaR levels that give the capital of the storm analysis (Table 14)."""
    heading(f"CHECK 2 - VaR WITH THREE DEFINITIONS OF THE EMPIRICAL QUANTILE, B = {B} (Table 14)")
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
            row[k] = f"{np.subtract(*np.percentile(v, [97.5, 2.5])) / s.capital:.0%}"
        rows.append(row)
    print("relative width of the bootstrap interval of VaR, severe storms:")
    print(pd.DataFrame(rows).to_string(index=False))


# CHECK 3 - GARCH vs GJR-GARCH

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
    """Relative widths of the asymptotic intervals of all measures at equal capital for the
    residuals z, as in Part 4 of financial_analysis.py."""
    xs = np.sort(z)
    widths = {}
    for tau in GJR_LEVELS:
        C = estimate("ES", xs, tau)
        for m in MEASURES:
            level = tau if m == "ES" else match_level(m, xs, C)
            widths[(tau, m)] = relative_width(m, xs, level, C)
    return widths


def check3_volatility_model(loss):
    """Fits GARCH and GJR-GARCH, compares the parameters and the fit (Table 26), and repeats
    the comparison at equal capital on the residuals of both models (Table 27)."""
    heading("CHECK 3 - GARCH(1,1) AND GJR-GARCH(1,1), Student-t innovations (Tables 26, 27)")
    parameters, widths = [], []
    for name, leverage in (("GARCH(1,1)", False), ("GJR-GARCH(1,1)", True)):
        res = fit_garch(loss, leverage=leverage)
        z = pd.Series(res.std_resid).dropna().to_numpy()
        par = res.params
        # The package adds its extra term gamma to NEGATIVE shocks. Losses are positive
        # here, so gamma acts on gains: effect of a loss = alpha, of a gain = alpha + gamma
        a_loss = par["alpha[1]"]
        a_gain = par["alpha[1]"] + (par["gamma[1]"] if leverage else 0.0)
        parameters.append({"Model": name, "ARCH effect of a loss": f"{a_loss:.3f}",
                           "ARCH effect of a gain": f"{a_gain:.3f}",
                           "beta": f"{par['beta[1]']:.3f}", "nu": f"{par['nu']:.2f}",
                           "BIC": f"{res.bic:.0f}", "Sign-bias t": f"{sign_bias_t(z):.2f}"})
        w = widths_at_equal_capital(z)
        for tau in GJR_LEVELS:
            widths.append({"Model": name, "Capital": f"ES-{tau * 100:g}",
                           **{m: f"{w[(tau, m)]:.1%}" for m in MEASURES}})
    print(pd.DataFrame(parameters).to_string(index=False))
    print("\nrelative width of the asymptotic interval at equal capital:")
    print(pd.DataFrame(widths).to_string(index=False))


# RUN EVERYTHING

def main():
    """Loads the data and runs the three checks."""
    storms = severe_storms(load_events(last_year=2024, dollars=2024))
    residuals = np.sort(pd.read_csv(RESIDUALS_CSV)["z"].to_numpy())
    check1_tail_index(storms, residuals)
    check2_quantile_definitions(storms)
    check3_volatility_model(load_losses())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with log_to(OUT / "robustness_output.txt"):
        main()
