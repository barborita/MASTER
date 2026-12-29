"""
REGULATORY PAIR WITH KNOWN TRUTH: VaR_0.99 against ES_0.975 (thesis, Section 7.6, Table 9)
==========================================================================================
On the S&P 500 residuals the two interval widths of VaR_0.99 disagree (asymptotic
formula 13.6%, bootstrap 9.4%), so these data alone cannot say which measure of the
pair is more precise. Here samples of the same size, n = 6724, are drawn from
distributions whose true VaR and ES are known, so the real precision can be measured.

Two comparisons:
  own levels      VaR at p = 0.99 against ES at tau = 0.975 (what the Basel rules use)
  equal capital   ES at the level tau* at which the true ES equals the true VaR_0.99

For every distribution and sample size, over R = 2000 samples:
  true width        spread (2.5% to 97.5%) of the estimates / true value
                    -> the real precision, no formula involved (Table 9)
  formula width     average width of the asymptotic 95% interval, and its coverage
                    (share of the intervals that contain the truth)
  bootstrap width   the same for the bootstrap interval, on the first 200 samples

Theory for comparison (Danielsson & Zhou 2016): at the own levels the ratio of the
variances ES_0.975 / VaR_0.99 tends to 4(a-1) / (5(a-2)), which equals 1 at tail
index a = 6.

Output (2. results/basel): basel_output.txt, basel_pair_sim.csv, basel_pair_sim.tex
Run time: about 2 minutes.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

from output_tools import RESULTS, banner, latex_table, log_to
from risk_measures import Z95, estimate, estimate_and_se

OUT = RESULTS / "basel"
R = 2000                       # simulated samples per setting
R_BOOT, B = 200, 500           # samples with a bootstrap, resamples per sample
NS = [1000, 6724]              # four years of days, and the size of the S&P 500 sample
P_VAR, TAU_ES = 0.99, 0.975


# ===========================================================================
# DISTRIBUTIONS: random samples and true values
# ===========================================================================
class StudentT:
    """Student-t distribution; its tail index equals the degrees of freedom."""

    def __init__(self, nu):
        self.name, self.tail_index = f"Student-t, nu = {nu}", nu

    def sample(self, rng, n):
        """n random losses."""
        return stats.t.rvs(self.tail_index, size=n, random_state=rng)

    def true_var(self, p):
        """True VaR at level p."""
        return stats.t.ppf(p, self.tail_index)

    def true_es(self, tau):
        """True ES at level tau."""
        nu, q = self.tail_index, self.true_var(tau)
        return stats.t.pdf(q, nu) / (1 - tau) * (nu + q * q) / (nu - 1)

    def prob_above(self, x):
        """Probability of a loss above x."""
        return stats.t.sf(x, self.tail_index)


class Pareto:
    """Pareto distribution F(x) = 1 - x^(-a) for x >= 1, with tail index a."""

    def __init__(self, a):
        self.name, self.tail_index = f"Pareto, a = {a}", a

    def sample(self, rng, n):
        """n random losses."""
        return (1 - rng.random(n)) ** (-1 / self.tail_index)

    def true_var(self, p):
        """True VaR at level p."""
        return (1 - p) ** (-1 / self.tail_index)

    def true_es(self, tau):
        """True ES at level tau."""
        a = self.tail_index
        return a / (a - 1) * self.true_var(tau)

    def prob_above(self, x):
        """Probability of a loss above x."""
        return x ** (-self.tail_index)


# the position in this list is part of the random seed, so do not change the order
DISTRIBUTIONS = [StudentT(3), StudentT(4), StudentT(6), Pareto(4), Pareto(3), Pareto(2.5)]


# ===========================================================================
# ONE SETTING OF THE SIMULATION
# ===========================================================================
def run_setting(dist, n, seed):
    """Simulate R samples of size n; returns one result row per case."""
    rng = np.random.default_rng([seed, n, 99])                      # reproducible
    var_true, es_true = dist.true_var(P_VAR), dist.true_es(TAU_ES)
    tau_equal = brentq(lambda t: dist.true_es(t) - var_true, 0.5, 0.9999)
    # case -> (measure, level, true value)
    cases = {"VaR-99": ("VaR", P_VAR, var_true),
             "ES-97.5": ("ES", TAU_ES, es_true),
             "ES at equal capital": ("ES", tau_equal, var_true)}
    est = {c: np.empty(R) for c in cases}
    se = {c: np.empty(R) for c in cases}
    boot_width = {c: [] for c in cases}
    boot_hits = {c: 0 for c in cases}
    for r in range(R):
        xs = np.sort(dist.sample(rng, n))
        for c, (measure, level, _) in cases.items():
            est[c][r], se[c][r] = estimate_and_se(measure, xs, level)
        if r < R_BOOT:
            resamples = np.sort(xs[rng.integers(0, n, (B, n))], axis=1)
            for c, (measure, level, truth) in cases.items():
                lo, hi = np.percentile([estimate(measure, s, level) for s in resamples],
                                       [2.5, 97.5])
                boot_width[c].append((hi - lo) / truth)
                boot_hits[c] += lo <= truth <= hi
    rows = []
    for c, (_, level, truth) in cases.items():
        lo, hi = np.percentile(est[c], [2.5, 97.5])
        rows.append(dict(distribution=dist.name, tail_index=dist.tail_index, n=n, case=c,
                         level=level, truth=truth, true_width=(hi - lo) / truth,
                         formula_width=np.mean(2 * Z95 * se[c]) / truth,
                         formula_coverage=np.mean(np.abs(est[c] - truth) <= Z95 * se[c]),
                         boot_width=np.mean(boot_width[c]),
                         boot_coverage=boot_hits[c] / R_BOOT,
                         obs_above=n * dist.prob_above(truth)))
    return rows


# ===========================================================================
# PRINTED SUMMARY AND LATEX TABLE
# ===========================================================================
def print_results(res):
    """Prints the three widths and the coverages of every setting, and the ratio of the
    true widths of ES and VaR. A ratio above 1 means that VaR is more precise."""
    banner("TRUE relative width (formula width, coverage | bootstrap width, coverage)")
    for (name, n), s in res.groupby(["distribution", "n"], sort=False):
        print(f"\n{name}, n = {n}")
        for _, r in s.iterrows():
            print(f"  {r.case:<22} level {r.level:.4f}  true {r.true_width:6.1%}   "
                  f"formula {r.formula_width:6.1%} ({r.formula_coverage:4.0%})   "
                  f"bootstrap {r.boot_width:6.1%} ({r.boot_coverage:4.0%})")
        w = s.set_index("case").true_width
        print(f"  ES-97.5 / VaR-99 true width: {w['ES-97.5'] / w['VaR-99']:.2f}   "
              f"ES (equal capital) / VaR-99: {w['ES at equal capital'] / w['VaR-99']:.2f}")
    print("\ntheory at the own levels, ratio of the widths ES-97.5 / VaR-99: " + ", ".join(
        f"a = {a}: {np.sqrt(4 * (a - 1) / (5 * (a - 2))):.2f}" for a in (2.5, 3, 4, 6)))


def save_table(res):
    """Saves the same results as a LaTeX table (basel_pair_sim.tex)."""
    table = pd.DataFrame({
        "Data": res.distribution + ", n = " + res.n.astype(str),
        "Measure": res.case.str.replace("ES at equal capital", "ES, equal capital"),
        "Level": res.level.map(lambda v: f"{v:.4f}".rstrip("0")),
        "True width": res.true_width.map(lambda v: f"{v:.1%}"),
        "Formula (coverage)": [f"{w:.1%} ({c:.0%})" for w, c in
                               zip(res.formula_width, res.formula_coverage)],
        "Bootstrap (coverage)": [f"{w:.1%} ({c:.0%})" for w, c in
                                 zip(res.boot_width, res.boot_coverage)]})
    latex_table(table, OUT / "basel_pair_sim.tex",
                "Basel pair with known truth: true relative width of VaR-99, ES-97.5 and "
                "of ES at the capital of VaR-99, with the formula and bootstrap widths "
                "and their coverage", "tab:basel-sim")


def main():
    """Simulates all distributions and sample sizes, then saves and prints the results."""
    rows = []
    for k, dist in enumerate(DISTRIBUTIONS):
        for n in NS:
            rows += run_setting(dist, n, seed=k)
            print(f"done: {dist.name}, n = {n}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "basel_pair_sim.csv", index=False)
    print_results(res)
    save_table(res)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with log_to(OUT / "basel_output.txt"):
        main()
