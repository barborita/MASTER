"""
Week 1 replication: Debrauwer, Gijbels & Herrmann (2025), EJS 19, 2456-2510.

What this script does
  1. Loads the NOAA billion-dollar disasters file and rebuilds Table 6
     (event counts and total costs per disaster type, 1980-2023).
  2. Estimates Expected Shortfall for severe storms with the paper's three
     square-loss estimators (Section 3.1) and compares with Table 7.
  3. Computes the asymptotic variance, eq. (18), and 95% confidence
     intervals, compared with Table 8.
  4. Does the same for a quantile-type measure (Corollary 3.12, eq. 26)
     and prints the first "relative precision" comparison - the core
     quantity of the thesis.

Requirements:  pip install numpy pandas scipy
"""

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from pathlib import Path
CSV_PATH = Path(__file__).parent / "events-US-1980-2024-Q4.csv"

# CPI-U annual averages, used to rebase 2024 dollars to 2023 dollars
CPI_2023, CPI_2024 = 304.702, 313.689


# ---------------------------------------------------------------------------
# 1. Data and Table 6
# ---------------------------------------------------------------------------
def load_events(path):
    df = pd.read_csv(path, skiprows=2)            # two title lines on top
    df["year"] = df["Begin Date"] // 10000        # dates look like 19800410
    df = df[df["year"] <= 2023].copy()            # paper's window
    # costs are in millions of 2024 dollars -> billions of 2023 dollars
    df["cost"] = df["CPI-Adjusted Cost"] / (CPI_2024 / CPI_2023) / 1000
    return df


PAPER_TABLE6 = {  # (events, total cost $bn) from the paper
    "Drought": (30, 334.8), "Flooding": (41, 190.2), "Freeze": (9, 36.0),
    "Severe Storm": (177, 423.1), "Tropical Cyclone": (60, 1359.0),
    "Wildfire": (21, 135.5), "Winter Storm": (22, 97.1),
}


def print_table6(df):
    print("=" * 66)
    print("TABLE 6 REPLICATION  (1980-2023, billions of 2023 USD)")
    print("=" * 66)
    print(f"{'Type':<18}{'n (ours)':>10}{'n (paper)':>11}"
          f"{'$bn (ours)':>13}{'$bn (paper)':>13}")
    for t, (n_p, c_p) in PAPER_TABLE6.items():
        sub = df[df["Disaster"] == t]
        print(f"{t:<18}{len(sub):>10}{n_p:>11}{sub['cost'].sum():>13.1f}{c_p:>13.1f}")
    print(f"{'All':<18}{len(df):>10}{360:>11}{df['cost'].sum():>13.1f}{2575.7:>13.1f}")
    print("\nNote: the final NOAA archive contains events added/revised after")
    print("the paper's snapshot, so counts are slightly higher. Expected.\n")


# ---------------------------------------------------------------------------
# 2. Distortion density and the three square-loss estimators (Section 3.1)
# ---------------------------------------------------------------------------
def d_ES(u, tau):
    """Table A.3, entry 5: d_tau(u) = 1/(1-tau) for u > tau, else 0."""
    return np.where(u > tau, 1.0 / (1.0 - tau), 0.0)


def D_ES(u, tau):
    """Its CDF: D_tau(u) = (u - tau)/(1 - tau) for u >= tau."""
    return np.clip((u - tau) / (1.0 - tau), 0.0, 1.0)


def estimators_square_loss(x, tau):
    x = np.sort(x)
    n = len(x)
    i = np.arange(1, n + 1)
    u = i / (n + 1)                 # the paper's (n+1) rescaling - keep it
    w = d_ES(u, tau)

    e_LM = np.mean(w * x)                                       # e^LM
    e_M = e_LM / np.mean(w)                                     # e^M
    e_L = np.sum((D_ES(i / (n + 1), tau) - D_ES((i - 1) / (n + 1), tau)) * x)  # e^L
    return e_L, e_LM, e_M


# ---------------------------------------------------------------------------
# 3. Asymptotic variance, eq. (18), with the empirical CDF plugged in
# ---------------------------------------------------------------------------
def sigma2_eq18(x, tau):
    """
    sigma^2 = int int [F(min(s,t)) - F(s)F(t)] d(F(s)) d(F(t)) ds dt
    The empirical CDF is constant between order statistics, so the double
    integral becomes a double sum over the gaps between sorted observations.
    """
    x = np.sort(x)
    n = len(x)
    u = np.arange(1, n) / (n + 1)          # F_n on [x_(i), x_(i+1))
    gap = np.diff(x)                       # lengths of those intervals
    a = d_ES(u, tau) * gap
    K = np.minimum.outer(u, u) - np.outer(u, u)
    return a @ K @ a


def ci_square_loss(x, tau, z=1.96):
    est = estimators_square_loss(x, tau)[1]           # use e^LM
    se = np.sqrt(sigma2_eq18(x, tau) / len(x))
    return est, est - z * se, est + z * se


# ---------------------------------------------------------------------------
# 4. Quantile-type measure: delta-quantile of the ES-distorted variable
#    For the ES distortion, D_tau(F(t)) = delta  <=>  F(t) = tau + delta(1-tau),
#    so the target is simply an ordinary quantile of X at level p.
#    Variance: Corollary 3.12 / eq. (26),  p(1-p) / f(t0)^2.
# ---------------------------------------------------------------------------
def ci_quantile(x, tau, delta, z=1.96):
    x = np.sort(x)
    n = len(x)
    p = tau + delta * (1.0 - tau)
    k = int(np.ceil(p * (n + 1)))           # F_n^{-1}(p) with (n+1) scaling
    t0 = x[min(max(k, 1), n) - 1]
    f_hat = gaussian_kde(x)(t0)[0]          # paper uses Sheather-Jones in R;
                                            # scipy's default (Scott) differs
    se = np.sqrt(p * (1 - p) / f_hat**2 / n)
    return t0, t0 - z * se, t0 + z * se


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = load_events(CSV_PATH)
    print_table6(df)

    x = df.loc[df["Disaster"] == "Severe Storm", "cost"].to_numpy()
    print("=" * 66)
    print(f"SEVERE STORMS, n = {len(x)}")
    print("=" * 66)

    # Table 7: ES estimates
    paper_ES = {0.85: 5.73, 0.95: 9.21}
    print("\nExpected Shortfall (square loss + ES distortion), cf. Table 7")
    print(f"{'tau':>6}{'e^L':>9}{'e^LM':>9}{'e^M':>9}{'paper':>9}")
    for tau in (0.85, 0.95):
        eL, eLM, eM = estimators_square_loss(x, tau)
        print(f"{tau:>6}{eL:>9.2f}{eLM:>9.2f}{eM:>9.2f}{paper_ES[tau]:>9.2f}")

    # Table 8: confidence intervals + the thesis quantity
    paper_CI = {("ES", 0.85): (4.35, 7.12), ("ES", 0.95): (6.04, 12.37),
                ("Q25", 0.85): (3.39, 4.55), ("Q25", 0.95): (4.51, 6.97)}
    print("\n95% CIs and RELATIVE PRECISION (CI length / estimate), cf. Table 8")
    print(f"{'measure':<12}{'tau':>6}{'est':>8}{'CI (ours)':>18}"
          f"{'CI (paper)':>18}{'rel. width':>12}")
    for tau in (0.85, 0.95):
        for name, fn in (("ES", lambda: ci_square_loss(x, tau)),
                         ("Q25", lambda: ci_quantile(x, tau, 0.25))):
            est, lo, hi = fn()
            plo, phi = paper_CI[(name, tau)]
            print(f"{name:<12}{tau:>6}{est:>8.2f}"
                  f"{f'[{lo:.2f}, {hi:.2f}]':>18}{f'[{plo:.2f}, {phi:.2f}]':>18}"
                  f"{(hi - lo) / est:>11.0%}")
    print("\n'rel. width' is the first number of the thesis: how much relative")
    print("uncertainty each risk measure carries at the same sample size.")

    """
Week 1, part 2: distortion risk measures from Table A.3 of
Debrauwer, Gijbels & Herrmann (2025), severe-storm data.

All measures here use SQUARE loss, so each one is
      e_tau = E[X_D] = int F^{-1}(u) d_tau(u) du
estimated by e^M (Section 3.1; e^LM divided by the mean weight), with asymptotic variance eq. (18).
The only thing that changes between measures is the density d_tau.

Two tables are printed:
  A. same parameter value (only meaningful for ES and extremiles,
     whose parameter is a probability level)
  B. MATCHED CAPITAL: every family's parameter is tuned so its estimate
     equals ES at 0.85 / 0.95; then relative CI widths are comparable.
     This is the comparison protocol for the thesis.

Requirements: pip install numpy pandas scipy
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq

CSV_PATH = Path(__file__).parent / "events-US-1980-2024-Q4.csv"
CPI_2023, CPI_2024 = 304.702, 313.689


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_severe_storms(path):
    df = pd.read_csv(path, skiprows=2)
    df["year"] = df["Begin Date"] // 10000
    df = df[df["year"] <= 2023]
    cost = df["CPI-Adjusted Cost"] / (CPI_2024 / CPI_2023) / 1000   # $bn, 2023
    return np.sort(cost[df["Disaster"] == "Severe Storm"].to_numpy())


# ---------------------------------------------------------------------------
# Distortion densities d_tau(u), Table A.3.
# Each takes u in (0,1) and a parameter; all put more weight on large losses
# as the parameter grows.
# ---------------------------------------------------------------------------
def d_ES(u, tau):
    """Entry 5, expected shortfall. tau in (0,1)."""
    return np.where(u > tau, 1.0 / (1.0 - tau), 0.0)


def d_extremile(u, tau):
    """Entry 2, K_tau / J_tau of eq. (4)-(11). tau in (0,1)."""
    if tau >= 0.5:
        r = np.log(0.5) / np.log(tau)
        return r * u ** (r - 1.0)
    s = np.log(0.5) / np.log(1.0 - tau)
    return s * (1.0 - u) ** (s - 1.0)


def d_PH(u, tau):
    """Entry 7, proportional hazard, g(u) = u^(1/tau). tau >= 1."""
    return (1.0 / tau) * (1.0 - u) ** (1.0 / tau - 1.0)


def d_MINVAR(u, tau):
    """Entry 8, D(u) = u^(tau+1). tau >= 0.
    NB: identical to the extremile family for tau_ext >= 1/2, with
    tau_MINVAR + 1 = r(tau_ext). Matching rows in the output confirm it."""
    return (tau + 1.0) * u ** tau


def d_MAXVAR(u, tau):
    """Entry 9, D(u) = 1 - (1-u)^(1/(tau+1)). tau >= 0.
    NB: identical to proportional hazard with tau_PH = tau_MAXVAR + 1."""
    return (1.0 / (tau + 1.0)) * (1.0 - u) ** (-tau / (tau + 1.0))


# name: (density, lower bound, upper bound of parameter for calibration)
FAMILIES = {
    "ES":        (d_ES,        0.0,  0.999),
    "Extremile": (d_extremile, 0.5,  0.9999),
    "PH":        (d_PH,        1.0,  500.0),
    "MINVAR":    (d_MINVAR,    0.0,  2000.0),
    "MAXVAR":    (d_MAXVAR,    0.0,  2000.0),
}


# ---------------------------------------------------------------------------
# Estimator e^LM and variance eq. (18), for any density d
# ---------------------------------------------------------------------------
def weights(n, d, tau):
    u = np.arange(1, n + 1) / (n + 1)       # (n+1) scaling: never evaluate at 0 or 1
    return d(u, tau)


def e_LM(x, d, tau):
    return np.mean(weights(len(x), d, tau) * x)


def e_M(x, d, tau):
    """e^M = e^LM / mean weight. Weights then sum to one, which keeps the
    estimator meaningful when d_tau piles its mass near u = 1."""
    w = weights(len(x), d, tau)
    return np.sum(w * x) / np.sum(w)


def grid_mass(n, d, tau):
    """mean weight = share of d_tau the sample grid actually 'sees'.
    Close to 1: fine. Well below 1: the measure asks about a part of the
    distribution beyond the data (the paper's breakdown at tau = n/(n+1))."""
    return np.mean(weights(n, d, tau))


def sigma2_eq18(x, d, tau):
    n = len(x)
    u = np.arange(1, n) / (n + 1)           # F_n on each gap [x_(i), x_(i+1))
    a = d(u, tau) * np.diff(x)
    K = np.minimum.outer(u, u) - np.outer(u, u)
    return a @ K @ a


def summary(x, d, tau, z=1.96):
    est = e_M(x, d, tau)
    se = np.sqrt(sigma2_eq18(x, d, tau) / len(x))
    lo, hi = est - z * se, est + z * se
    return est, lo, hi, (hi - lo) / est


def calibrate(x, d, lo, hi, target):
    """Find the parameter whose estimate equals `target` (matched capital)."""
    f = lambda p: e_M(x, d, p) - target
    if f(lo) > 0 or f(hi) < 0:
        return None                          # target not reachable in range
    return brentq(f, lo, hi, xtol=1e-10)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    x = load_severe_storms(CSV_PATH)
    print(f"Severe storms, n = {len(x)}, costs in $bn (2023)\n")

    header = (f"{'measure':<11}{'param':>9}{'est':>8}{'95% CI':>18}"
              f"{'rel. width':>12}{'grid mass':>11}")

    # A. same parameter (only ES and extremiles share a probability-level scale)
    print("=" * 69)
    print("A. SAME LEVEL tau  (ES vs extremile)")
    print("=" * 69)
    print(header)
    for tau in (0.85, 0.95):
        for name in ("ES", "Extremile"):
            d = FAMILIES[name][0]
            est, lo, hi, rw = summary(x, d, tau)
            gm = grid_mass(len(x), d, tau)
            print(f"{name:<11}{tau:>9.3f}{est:>8.2f}{f'[{lo:.2f}, {hi:.2f}]':>18}{rw:>11.0%}{gm:>11.2f}")
        print()

    # B. matched capital
    for tau_ref in (0.85, 0.95):
        target = e_M(x, d_ES, tau_ref)
        print("=" * 69)
        print(f"B. MATCHED CAPITAL: every measure tuned to ES_{tau_ref} = {target:.2f}")
        print("=" * 69)
        print(header)
        for name, (d, lo_p, hi_p) in FAMILIES.items():
            p = tau_ref if name == "ES" else calibrate(x, d, lo_p, hi_p, target)
            if p is None:
                print(f"{name:<11}{'n/a':>9}   target not reachable")
                continue
            est, lo, hi, rw = summary(x, d, p)
            gm = grid_mass(len(x), d, p)
            print(f"{name:<11}{p:>9.3f}{est:>8.2f}{f'[{lo:.2f}, {hi:.2f}]':>18}{rw:>11.0%}{gm:>11.2f}")
        print()

    print("Same estimate, different uncertainty: 'rel. width' now compares the")
    print("statistical price of each measure at an equal capital requirement.")

    """
Week 1, part 3: VaR-99 vs ES-97.5, plus a bootstrap check of the
asymptotic confidence intervals.  Severe-storm data.

Paper: Debrauwer, Gijbels & Herrmann (2025), EJS 19, 2456-2510.

  VaR_p  : quantile loss, D(u) = u.   Estimator: empirical quantile.
           Variance: Corollary 3.12 -> p(1-p) / f(t0)^2   (needs a density
           estimate at t0; we mimic the paper's Section 6 bandwidth rule).
  ES_tau : square loss, ES distortion (Table A.3, entry 5).
           Estimator: e^M.  Variance: eq. (18).

Three tables:
  1. Basel pair as regulators define it (VaR-99 and ES-97.5)
  2. Matched capital: the ES level whose estimate equals VaR-99
  3. Bootstrap vs asymptotic CI widths - do the paper's intervals hold at n = 186?

Requirements: pip install numpy pandas scipy
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq

CSV_PATH = Path(__file__).parent / "events-US-1980-2024-Q4.csv"
CPI_2023, CPI_2024 = 304.702, 313.689
Z = 1.96
B = 2000                      # bootstrap resamples
rng = np.random.default_rng(2026)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_severe_storms(path):
    df = pd.read_csv(path, skiprows=2)
    df["year"] = df["Begin Date"] // 10000
    df = df[df["year"] <= 2023]
    cost = df["CPI-Adjusted Cost"] / (CPI_2024 / CPI_2023) / 1000   # $bn, 2023
    return np.sort(cost[df["Disaster"] == "Severe Storm"].to_numpy())


# ---------------------------------------------------------------------------
# VaR: empirical quantile, with the paper's (n+1) convention (Section 3.1):
# F_n^{-1}(p) = X_{k:n} with (k-1)/(n+1) < p <= k/(n+1)
# ---------------------------------------------------------------------------
def var_index(n, p):
    return min(max(int(np.ceil(p * (n + 1))), 1), n)       # 1-based k


def var_est(x, p):
    x = np.sort(x)
    return x[var_index(len(x), p) - 1]


def kde_at(x, t0, min_share=0.10):
    """Gaussian KDE at t0. Bandwidth = Silverman's rule, enlarged if needed so
    that at least 10% of the observations lie within one bandwidth of t0 -
    the same safeguard the paper applies in Section 6 (they start from
    Sheather-Jones in R; scipy has no SJ, so the starting point differs)."""
    n = len(x)
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    h = 0.9 * min(x.std(ddof=1), iqr / 1.34) * n ** (-0.2)
    k = int(np.ceil(min_share * n))
    h = max(h, np.sort(np.abs(x - t0))[k - 1])
    f = np.mean(np.exp(-0.5 * ((t0 - x) / h) ** 2)) / (h * np.sqrt(2 * np.pi))
    return f, h


def var_ci(x, p):
    t0 = var_est(x, p)
    f, h = kde_at(x, t0)
    se = np.sqrt(p * (1 - p) / f ** 2 / len(x))
    return t0, t0 - Z * se, t0 + Z * se


# ---------------------------------------------------------------------------
# ES: e^M with ES distortion, variance eq. (18)
# ---------------------------------------------------------------------------
def d_ES(u, tau):
    return np.where(u > tau, 1.0 / (1.0 - tau), 0.0)


def es_est(x, tau):
    x = np.sort(x)
    u = np.arange(1, len(x) + 1) / (len(x) + 1)
    w = d_ES(u, tau)
    return np.sum(w * x) / np.sum(w)


def es_ci(x, tau):
    x = np.sort(x)
    n = len(x)
    u = np.arange(1, n) / (n + 1)
    a = d_ES(u, tau) * np.diff(x)
    K = np.minimum.outer(u, u) - np.outer(u, u)
    se = np.sqrt((a @ K @ a) / n)
    est = es_est(x, tau)
    return est, est - Z * se, est + Z * se


def n_tail(n, tau):
    """How many observations actually carry weight in ES_tau."""
    u = np.arange(1, n + 1) / (n + 1)
    return int(np.sum(u > tau))


# ---------------------------------------------------------------------------
# Bootstrap: resample the data with replacement, re-estimate, take the
# 2.5% and 97.5% percentiles. Makes no use of the asymptotic formulas.
# ---------------------------------------------------------------------------
def bootstrap_ci(x, estimator):
    n = len(x)
    stats = np.array([estimator(rng.choice(x, n, replace=True)) for _ in range(B)])
    return np.percentile(stats, [2.5, 97.5]), stats


def row(name, est, lo, hi, extra=""):
    print(f"{name:<14}{est:>8.2f}{f'[{lo:.2f}, {hi:.2f}]':>18}"
          f"{(hi - lo) / est:>11.0%}   {extra}")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    x = load_severe_storms(CSV_PATH)
    n = len(x)
    print(f"Severe storms, n = {n}, costs in $bn (2023)\n")
    hdr = f"{'measure':<14}{'est':>8}{'95% CI':>18}{'rel. width':>11}   notes"

    # 1. Basel pair
    print("=" * 72)
    print("1. BASEL PAIR  (VaR-99 replaced by ES-97.5 under FRTB)")
    print("=" * 72)
    print(hdr)
    k = var_index(n, 0.99)
    v, vlo, vhi = var_ci(x, 0.99)
    row("VaR-99", v, vlo, vhi, f"= X_({k}:{n}), rank {n - k + 1} from the top")
    e, elo, ehi = es_ci(x, 0.975)
    row("ES-97.5", e, elo, ehi, f"averages the top {n_tail(n, 0.975)} observations")
    print(f"\nES-97.5 / VaR-99 = {e / v:.2f}   (about 1.0 for normal losses, >1 for")
    print("heavy tails. Below 1 here is a small-sample artefact: VaR-99 is the")
    print("single largest storm, ES-97.5 averages it with smaller ones.)\n")

    # 2. Matched capital: ES level giving the same number as VaR-99
    print("=" * 72)
    print("2. MATCHED CAPITAL: ES level whose estimate equals VaR-99")
    print("=" * 72)
    print(hdr)
    try:
        tau_star = brentq(lambda t: es_est(x, t) - v, 0.5, n / (n + 1) - 1e-9)
        e2, lo2, hi2 = es_ci(x, tau_star)
        row("VaR-99", v, vlo, vhi)
        m = n_tail(n, tau_star)
        if m < 3:
            print(f"ES-{100*tau_star:.1f}       uses only the top {m} observation(s):"
                  " DEGENERATE, eq. (18) returns ~0 width.")
            print("-> at this n, VaR-99 is the sample maximum and cannot be matched")
            print("   by any estimable ES level. The Basel comparison needs more data.")
        else:
            row(f"ES-{100*tau_star:.1f}", e2, lo2, hi2, f"top {m} observations")
    except ValueError:
        print("VaR-99 lies above every attainable ES level: at this n the 99%")
        print("quantile is (almost) the sample maximum, so no ES level matches it.")
    print()

    # 3. Bootstrap check
    print("=" * 72)
    print(f"3. ASYMPTOTIC (paper) vs BOOTSTRAP CI WIDTH, B = {B}")
    print("=" * 72)
    print(f"{'measure':<14}{'asympt.':>10}{'bootstrap':>11}{'ratio':>8}   verdict")
    checks = [
        ("ES-85",   lambda s: es_est(s, 0.85),  lambda: es_ci(x, 0.85)),
        ("ES-95",   lambda s: es_est(s, 0.95),  lambda: es_ci(x, 0.95)),
        ("ES-97.5", lambda s: es_est(s, 0.975), lambda: es_ci(x, 0.975)),
        ("VaR-95",  lambda s: var_est(s, 0.95), lambda: var_ci(x, 0.95)),
        ("VaR-99",  lambda s: var_est(s, 0.99), lambda: var_ci(x, 0.99)),
    ]
    for name, est_fn, ci_fn in checks:
        est, lo, hi = ci_fn()
        (blo, bhi), stats = bootstrap_ci(x, est_fn)
        a_w, b_w = hi - lo, bhi - blo
        r = a_w / b_w
        verdict = "agree" if 0.8 <= r <= 1.25 else (
            "asymptotic too narrow" if r < 0.8 else "asymptotic too wide")
        distinct = len(np.unique(stats))
        note = f"  ({distinct} distinct bootstrap values)" if distinct < 30 else ""
        print(f"{name:<14}{a_w:>10.2f}{b_w:>11.2f}{r:>8.2f}   {verdict}{note}")

    print("\nRatio near 1: the paper's intervals are usable at this sample size.")
    print("Far from 1: the asymptotics have not kicked in - that is the")
    print("coverage question the simulation chapter will answer properly.") 
    """
Plot the weight shapes d(u) of the distortion risk measures, each tuned to
the same capital as ES-85 on the severe-storm data (Table B of
week1_distortions.py).

Every risk measure here = weighted average of the sorted losses, and d(u)
is the weight a loss at position u gets (u = 0 smallest, u = 1 largest).

Requirements: pip install numpy matplotlib
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

N = 186                                   # severe storms, 1980-2023
LAST = N / (N + 1)                        # position of the largest storm

# parameters found by the matched-capital calibration (all give 5.72)
TAU_ES = 0.85
R_EXT = np.log(0.5) / np.log(0.924)       # extremile tau = 0.924 -> exponent r
TAU_PH = 5.594


def d_mean(u):      return np.ones_like(u)
def d_ES(u):        return np.where(u > TAU_ES, 1 / (1 - TAU_ES), 0.0)
def d_extremile(u): return R_EXT * u ** (R_EXT - 1)                    # = MINVAR
def d_PH(u):        return (1 / TAU_PH) * (1 - u) ** (1 / TAU_PH - 1)  # = MAXVAR


u = np.linspace(0.0005, 0.9995, 4000)

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(u, d_mean(u), color="grey", ls="--", lw=1.5, label="Mean (flat)")
ax.plot(u, d_ES(u), lw=2.2, label="ES-85 (hard cut-off)")
ax.plot(u, d_extremile(u), lw=2.2, label="Extremile = MINVAR (smooth ramp)")
ax.plot(u, d_PH(u), lw=2.2, label="PH = MAXVAR (flat, then unbounded spike)")

# where the data stop: weight to the right of this line has no storms behind it
ax.axvline(LAST, color="black", lw=1)
ax.axvspan(LAST, 1, color="red", alpha=0.12)
ax.text(LAST - 0.01, 11.2, f"largest storm\nu = {N}/{N+1}",
        ha="right", va="top", fontsize=9)

ax.set_xlim(0, 1)
ax.set_ylim(0, 12)
ax.set_xlabel("position u of a loss in the sorted sample  (0 = smallest, 1 = largest)")
ax.set_ylabel("weight d(u)")
ax.set_title("Weight shapes of risk measures with equal capital (5.72, severe storms)")
ax.legend(loc="upper left", frameon=False)
ax.grid(alpha=0.3)
fig.tight_layout()

out = Path(__file__).parent / "weight_shapes.png"
fig.savefig(out, dpi=200)
print(f"saved {out}")
plt.show()