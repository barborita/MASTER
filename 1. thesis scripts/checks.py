"""
CHECKS - every number in the thesis text that no main script produces
====================================================================
Run after financial_analysis.py (needs 2. results/sp500/sp500_garch_residuals.csv);
data from 0. data. The printout is also saved to 2. results/checks/checks_output.txt. Prints one block per claim, with the place in the
thesis it belongs to, so each sentence can be traced to code.

STORMS  (section "Stiprios audros")
  S1  sample: n, distinct values, mean, median, max; 1980-2023 count vs paper (177)
  S2  independence: lag-1 autocorrelation of costs in time order
  S3  identical distribution: Spearman correlation of cost with year
  S4  number of storms and median cost per decade
S&P 500 (section "S&P 500 dienos nuostoliai")
  F1  robust (sandwich) vs classical GARCH standard errors, Student-t and normal
      innovations: the largest relative difference
  F2  half-life of a volatility shock, data to 2024 vs data to 2026-09
  F3  residuals: mean, excess kurtosis, Jarque-Bera, largest residuals, rank of
      2025-04-04
  F4  Hill tail index of the residual loss tail in 2000-2012 and 2013-2026
  F5  matched-capital formula widths with and without the COVID period
Requirements: numpy, pandas, scipy, arch
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from arch import arch_model
from financial_analysis import (e_M, d_ES, match, estimate_and_se, MEASURES, Z95)

HERE = Path(__file__).parent
DATA = HERE.parent / "0. data"
SP500 = HERE.parent / "2. results" / "sp500"
OUT = HERE.parent / "2. results" / "checks"         # the printout is also saved here
OUT.mkdir(parents=True, exist_ok=True)
COVID = ("2020-02-19", "2020-06-30")       # removed in F5 (crash and rebound)


def banner(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def hill(x, k):
    xd = np.sort(x)[::-1]
    return 1.0 / (np.mean(np.log(xd[:k])) - np.log(xd[k]))


# ---------------------------------------------------------------- storms
def storms():
    df = pd.read_csv(DATA / "events-US-1980-2024-Q4.csv", skiprows=2)
    df["year"] = df["Begin Date"] // 10000
    s = df[(df.Disaster == "Severe Storm") & (df.year <= 2024)].sort_values("Begin Date")
    x = s["CPI-Adjusted Cost"].to_numpy() / 1000                  # $bn, 2024
    banner("S1  STORM SAMPLE")
    print(f"n = {len(x)}, distinct values = {len(np.unique(x))}, mean {x.mean():.2f}, "
          f"median {np.median(x):.2f}, max {x.max():.2f} ($bn, 2024)")
    print(f"1980-2023: {int((s.year <= 2023).sum())} storms (paper's Table 6: 177); "
          f"2024: {int((s.year == 2024).sum())}")
    banner("S2  INDEPENDENCE: lag-1 autocorrelation in time order")
    print(f"rho_1 = {np.corrcoef(x[:-1], x[1:])[0, 1]:.3f}   "
          f"(+-1.96/sqrt(n) band: +-{1.96 / np.sqrt(len(x)):.3f})")
    banner("S3  IDENTICAL DISTRIBUTION: Spearman correlation of cost with year")
    r = stats.spearmanr(s.year, x)
    print(f"rho = {r.statistic:.2f}, p = {r.pvalue:.2f}")
    banner("S4  STORMS PER DECADE")
    dec = (s.year // 10 * 10).rename("decade")
    print(pd.DataFrame({"storms": dec.value_counts().sort_index(),
                        "median $bn": pd.Series(x, index=s.index).groupby(dec).median().round(2)})
          .to_string())


# ---------------------------------------------------------------- S&P 500
def losses(csv):
    d = pd.read_csv(DATA / csv, parse_dates=["date"], index_col="date")
    return (-100 * np.log(d["close"]).diff()).dropna()


def fit(loss, dist):
    m = arch_model(loss.values, mean="AR", lags=1, vol="GARCH", p=1, q=1, dist=dist,
                   rescale=False)
    return m.fit(disp="off", cov_type="robust"), m.fit(disp="off", cov_type="classic")


def sp500():
    loss = losses("sp500_daily_2000_2026Q3.csv")
    banner("F1  ROBUST vs CLASSICAL STANDARD ERRORS (largest |robust / classical - 1|)")
    for dist, label in (("t", "Student-t"), ("normal", "normal")):
        rob, cla = fit(loss, dist)
        ratio = (rob.std_err / cla.std_err - 1).abs()
        print(f"{label:<10} max difference {ratio.max():.0%} (parameter {ratio.idxmax()})")

    banner("F2  HALF-LIFE OF A VOLATILITY SHOCK")
    for csv in ("sp500_daily_2000_2024.csv", "sp500_daily_2000_2026Q3.csv"):
        p = arch_model(losses(csv).values, mean="AR", lags=1, vol="GARCH", p=1, q=1,
                       dist="t", rescale=False).fit(disp="off").params
        pers = p["alpha[1]"] + p["beta[1]"]
        print(f"{csv}: alpha + beta = {pers:.4f}, half-life {np.log(.5) / np.log(pers):.0f} days")

    r = pd.read_csv(SP500 / "sp500_garch_residuals.csv", parse_dates=["date"], index_col="date")
    z = r.z
    banner("F3  RESIDUALS")
    jb = stats.jarque_bera(z)
    print(f"n = {len(z)}, mean {z.mean():.3f}, excess kurtosis {stats.kurtosis(z):.2f} "
          f"(losses: {stats.kurtosis(loss):.1f}), Jarque-Bera {jb.statistic:.0f} (p = {jb.pvalue:.1g})")
    top = r.sort_values("z", ascending=False).head(5)
    print("largest residuals:\n" + top.round(3).to_string())
    rank = int(z.rank(ascending=False)["2025-04-04"])
    print(f"2025-04-04: loss rank {int(r.loss.rank(ascending=False)['2025-04-04'])}, "
          f"residual rank {rank}")

    banner("F4  HILL TAIL INDEX OF THE RESIDUAL LOSS TAIL BY SUBPERIOD")
    for a, b in (("2000", "2012"), ("2013", "2026")):
        zp = z[a:b]
        zp = zp[zp > 0].to_numpy()
        ks = [k for k in (25, 50, 100) if k < len(zp)]
        print(f"{a}-{b}: n = {len(z[a:b])}, " +
              ", ".join(f"k = {k}: {hill(zp, k):.2f}" for k in ks))

    banner("F5  FORMULA WIDTHS WITH AND WITHOUT THE COVID PERIOD "
           f"({COVID[0]} to {COVID[1]} removed)")
    rows = []
    for label, zz in (("full", z), ("no COVID", z.drop(z[COVID[0]:COVID[1]].index))):
        xs = np.sort(zz.to_numpy())
        for lev in (0.80, 0.90, 0.95, 0.975, 0.99):
            C = e_M(xs, d_ES, lev)
            for m in MEASURES:
                p = lev if m == "ES" else match(m, xs, C)
                est, se = estimate_and_se(m, xs, p)
                rows.append((label, lev, m, 2 * Z95 * se / C))
    w = pd.DataFrame(rows, columns=["sample", "level", "measure", "w"]).pivot_table(
        index=["level", "measure"], columns="sample", values="w")
    w["difference (pp)"] = (w["no COVID"] - w["full"]) * 100
    print((w * [100, 100, 1]).round(2).unstack("measure").to_string())
    print(f"largest absolute change: {w['difference (pp)'].abs().max():.2f} percentage points")


if __name__ == "__main__":
    import contextlib, io, sys

    class Tee(io.TextIOBase):                      # print to screen AND to the file
        def __init__(self, *s): self.s = s
        def write(self, t):
            for x in self.s: x.write(t)
            return len(t)

    with open(OUT / "checks_output.txt", "w", encoding="utf-8") as f, \
            contextlib.redirect_stdout(Tee(sys.stdout, f)):
        storms()
        sp500()
