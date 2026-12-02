"""
BASEL PAIR WITH KNOWN TRUTH - VaR-99 (Basel II) vs ES-97.5 (FRTB)
=================================================================
On the S&P 500 residuals the two widths of VaR-99 disagree (formula 13.6%,
bootstrap 9.3%), so the data alone cannot say which of the Basel pair is more
precise. Here the truth is known: samples are drawn from distributions with the
tail index of the residuals (about 4) and with a lighter and a heavier tail,
at the S&P sample size n = 6724 and at n = 1000.

For each setting, over R samples:
  true width       spread (2.5%-97.5%) of the estimates / true value
                   -> the real precision, no formula involved
  formula width    mean of 2 * 1.96 * s.e. / true value (VaR: Hall-Sheather,
                   ES: eq. (18)) and the coverage of that 95% interval
  bootstrap width  for a subset of samples (B resamples each): mean percentile
                   width / true value and bootstrap coverage
Two comparisons:
  (a) OWN LEVELS      VaR at p = 0.99, ES at tau = 0.975 (what Basel does)
  (b) EQUAL CAPITAL   ES at the level tau* whose true ES equals the true VaR-99

Theory (Danielsson & Zhou 2016, Corollary 3): at own levels the variance ratio
ES-97.5 / VaR-99 tends to g(a) = 4(a-1) / (5(a-2)), equal to 1 at a = 6.

Estimators and standard errors are imported from financial_analysis.py, so they
are exactly the ones used on the S&P 500 data.
Requirements: numpy, scipy, pandas (+ the packages of financial_analysis.py)
Runtime: a few minutes.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
import financial_analysis as fa
from financial_analysis import (var_est, var_se_hall_sheather, e_M, se_eM, d_ES,
                                latex_table)

HERE = Path(__file__).parent
OUT = HERE.parent / "2. results" / "basel"          # outputs of this script
OUT.mkdir(parents=True, exist_ok=True)
fa.OUT = OUT                                         # latex_table() writes here
R = 2000                 # Monte Carlo samples per setting
R_BOOT, B = 200, 500     # samples with a bootstrap, resamples per sample
NS = [1000, 6724]        # four years, and the S&P 500 residual sample
P_VAR, T_ES = 0.99, 0.975
Z = 1.96


def t_es(tau, nu):
    q = stats.t.ppf(tau, nu)
    return stats.t.pdf(q, nu) / (1 - tau) * (nu + q * q) / (nu - 1)


DISTS = {
    "Student-t, nu = 3": dict(rvs=lambda rng, size: stats.t.rvs(3, size=size, random_state=rng),
                              var=lambda p: stats.t.ppf(p, 3), es=lambda t: t_es(t, 3), a=3),
    "Student-t, nu = 4": dict(rvs=lambda rng, size: stats.t.rvs(4, size=size, random_state=rng),
                              var=lambda p: stats.t.ppf(p, 4), es=lambda t: t_es(t, 4), a=4),
    "Student-t, nu = 6": dict(rvs=lambda rng, size: stats.t.rvs(6, size=size, random_state=rng),
                              var=lambda p: stats.t.ppf(p, 6), es=lambda t: t_es(t, 6), a=6),
    "Pareto, a = 4":     dict(rvs=lambda rng, size: (1 - rng.random(size)) ** (-1 / 4),
                              var=lambda p: (1 - p) ** (-1 / 4),
                              es=lambda t: 4 / 3 * (1 - t) ** (-1 / 4), a=4),
    "Pareto, a = 3":     dict(rvs=lambda rng, size: (1 - rng.random(size)) ** (-1 / 3),
                              var=lambda p: (1 - p) ** (-1 / 3),
                              es=lambda t: 3 / 2 * (1 - t) ** (-1 / 3), a=3),
    "Pareto, a = 2.5":   dict(rvs=lambda rng, size: (1 - rng.random(size)) ** (-1 / 2.5),
                              var=lambda p: (1 - p) ** (-1 / 2.5),
                              es=lambda t: 2.5 / 1.5 * (1 - t) ** (-1 / 2.5), a=2.5),
}


def run(name, d, n, seed):
    rng = np.random.default_rng([seed, n, 99])          # fixed seeds: reproducible
    v_true, e_true = d["var"](P_VAR), d["es"](T_ES)
    t_star = brentq(lambda t: d["es"](t) - v_true, 0.5, 0.9999)      # equal capital
    cases = {"VaR-99": (P_VAR, v_true), "ES-97.5": (T_ES, e_true),
             f"ES at equal capital": (t_star, v_true)}
    est = {c: np.empty(R) for c in cases}
    se = {c: np.empty(R) for c in cases}
    boot_w = {c: [] for c in cases}
    boot_hit = {c: 0 for c in cases}
    for r in range(R):
        xs = np.sort(d["rvs"](rng, n))
        for c, (lev, truth) in cases.items():
            if c == "VaR-99":
                est[c][r], se[c][r] = var_est(xs, lev), var_se_hall_sheather(xs, lev)
            else:
                est[c][r], se[c][r] = e_M(xs, d_ES, lev), se_eM(xs, d_ES, lev)
        if r < R_BOOT:
            bs = np.sort(xs[rng.integers(0, n, (B, n))], axis=1)
            for c, (lev, truth) in cases.items():
                b = (np.array([var_est(s, lev) for s in bs]) if c == "VaR-99"
                     else np.array([e_M(s, d_ES, lev) for s in bs]))
                lo, hi = np.percentile(b, [2.5, 97.5])
                boot_w[c].append((hi - lo) / truth)
                boot_hit[c] += lo <= truth <= hi
    rows = []
    for c, (lev, truth) in cases.items():
        lo, hi = np.percentile(est[c], [2.5, 97.5])
        rows.append(dict(distribution=name, tail_index=d["a"], n=n, case=c, level=lev,
                         truth=truth, true_width=(hi - lo) / truth,
                         formula_width=np.mean(2 * Z * se[c]) / truth,
                         formula_coverage=np.mean(np.abs(est[c] - truth) <= Z * se[c]),
                         boot_width=np.mean(boot_w[c]), boot_coverage=boot_hit[c] / R_BOOT,
                         obs_above=n * (stats.t.sf(truth, d["a"]) if "Student" in name
                                        else truth ** (-d["a"]))))
    return rows


if __name__ == "__main__":
    rows = []
    for k, (name, d) in enumerate(DISTS.items()):
        for n in NS:
            rows += run(name, d, n, seed=k)
            print(f"done: {name}, n = {n}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "basel_pair_sim.csv", index=False)

    print("\nTRUE relative width (formula width, coverage | bootstrap width, coverage)")
    for (name, n), s in res.groupby(["distribution", "n"], sort=False):
        print(f"\n{name}, n = {n}")
        for _, r in s.iterrows():
            print(f"  {r.case:<22} level {r.level:.4f}  true {r.true_width:6.1%}   "
                  f"formula {r.formula_width:6.1%} ({r.formula_coverage:4.0%})   "
                  f"bootstrap {r.boot_width:6.1%} ({r.boot_coverage:4.0%})")
        w = s.set_index("case").true_width
        print(f"  ES-97.5 / VaR-99 true width: {w['ES-97.5'] / w['VaR-99']:.2f}   "
              f"ES (equal capital) / VaR-99: {w['ES at equal capital'] / w['VaR-99']:.2f}")
    for a in (3, 4, 6):
        print(f"theory, own levels (D&Z): sqrt(g({a})) = {np.sqrt(4 * (a - 1) / (5 * (a - 2))):.2f}")

    tab = res.assign(**{
        "Data": res.distribution + ", n = " + res.n.astype(str),
        "Measure": res.case.str.replace("ES at equal capital", "ES, equal capital"),
        "Level": res.level.map(lambda v: f"{v:.4f}".rstrip("0")),
        "True width": res.true_width.map(lambda v: f"{v:.1%}"),
        "Formula (coverage)": [f"{w:.1%} ({c:.0%})" for w, c in
                               zip(res.formula_width, res.formula_coverage)],
        "Bootstrap (coverage)": [f"{w:.1%} ({c:.0%})" for w, c in
                                 zip(res.boot_width, res.boot_coverage)]})
    latex_table(tab[["Data", "Measure", "Level", "True width", "Formula (coverage)",
                     "Bootstrap (coverage)"]], "basel_pair_sim.tex",
                "Basel pair with known truth: true relative width of VaR-99, ES-97.5 and "
                "of ES at the capital of VaR-99, with the formula and bootstrap widths "
                "and their coverage", "tab:basel-sim")
    print("\nsaved basel_pair_sim.csv and basel_pair_sim.tex")
