"""
REGULATORY PAIR WITH KNOWN TRUTH: VaR_0.99 against ES_0.975 (thesis, Section 7.6, Table 9)
On the S&P 500 residuals the two interval widths of VaR_0.99 disagree (asymptotic
formula 13.6%, bootstrap 9.4%), so these data alone cannot say which measure of the
pair is more precise. Here samples of the same size, n = 6724, are drawn from
distributions whose true VaR and ES are known, so the real precision can be measured.

Two comparisons:
  own levels      VaR at p = 0.99 against ES at tau = 0.975 (what the Basel rules use)
  equal capital   ES at the level tau* at which the true ES equals the true VaR_0.99

For every distribution, over R = 2000 samples, the true width is the spread (2.5% to
97.5%) of the estimates divided by the true value. This is the real precision, no
formula is involved.

Theory for comparison (Danielsson & Zhou 2016): at the own levels the ratio of the
variances ES_0.975 / VaR_0.99 tends to 4(a-1) / (5(a-2)), which equals 1 at tail
index a = 6.

Output (2. results/basel): basel_output.txt (everything printed), basel_pair_sim.csv
Run time: about 1 minute.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

from output_tools import RESULTS, heading, log_to
from risk_measures import estimate

OUT = RESULTS / "basel"
R = 2000                       # simulated samples per distribution
N = 6724                       # the size of the S&P 500 sample
P_VAR, TAU_ES = 0.99, 0.975


# DISTRIBUTIONS: random samples and true values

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


# the position in this list is part of the random seed, so do not change the order
DISTRIBUTIONS = [StudentT(3), StudentT(4), StudentT(6), Pareto(4), Pareto(3), Pareto(2.5)]


# SIMULATION

def simulate(dist, seed):
    """Draws R samples of size N; returns one result row per case."""
    rng = np.random.default_rng([seed, N, 99])                      # reproducible
    var_true, es_true = dist.true_var(P_VAR), dist.true_es(TAU_ES)
    tau_equal = brentq(lambda t: dist.true_es(t) - var_true, 0.5, 0.9999)
    # case -> (measure, level, true value)
    cases = {"VaR-99": ("VaR", P_VAR, var_true),
             "ES-97.5": ("ES", TAU_ES, es_true),
             "ES at equal capital": ("ES", tau_equal, var_true)}
    est = {c: np.empty(R) for c in cases}
    for r in range(R):
        xs = np.sort(dist.sample(rng, N))
        for c, (measure, level, _) in cases.items():
            est[c][r] = estimate(measure, xs, level)
        if r < 200:
            rng.integers(0, N, (500, N))    # not used; it moves the generator to the state in
            #                                 which the samples of Table 9 were drawn
    rows = []
    for c, (_, level, truth) in cases.items():
        lo, hi = np.percentile(est[c], [2.5, 97.5])
        rows.append(dict(distribution=dist.name, tail_index=dist.tail_index, n=N, case=c,
                         level=level, truth=truth, true_width=(hi - lo) / truth))
    return rows


def print_results(res):
    """Prints the true widths for every distribution and the ratio of the widths of ES and
    VaR. A ratio above 1 means that VaR is more precise."""
    heading(f"TRUE RELATIVE WIDTH, n = {N}, R = {R} samples (Table 9)")
    for name, s in res.groupby("distribution", sort=False):
        w = s.set_index("case").true_width
        print(f"{name:<20}" + "   ".join(f"{c} {v:5.1%}" for c, v in w.items())
              + f"   ratio ES-97.5 / VaR-99: {w['ES-97.5'] / w['VaR-99']:.2f}")
    print("\ntheory at the own levels, ratio of the widths ES-97.5 / VaR-99: " + ", ".join(
        f"a = {a}: {np.sqrt(4 * (a - 1) / (5 * (a - 2))):.2f}" for a in (2.5, 3, 4, 6)))


def main():
    """Simulates all distributions, then saves and prints the results."""
    rows = []
    for k, dist in enumerate(DISTRIBUTIONS):
        rows += simulate(dist, seed=k)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "basel_pair_sim.csv", index=False)
    print_results(res)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with log_to(OUT / "basel_output.txt"):
        main()
