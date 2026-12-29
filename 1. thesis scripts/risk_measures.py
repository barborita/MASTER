"""
RISK MEASURES: estimators, standard errors and matching at equal capital
========================================================================
This is the core of the thesis code. Every other script imports the functions
below, so all chapters use exactly the same formulas.

The four risk measures (thesis, Example 3.5 and Table 2)
--------------------------------------------------------
    name in the code   level   meaning
    "VaR"              p       the p-quantile of the loss
    "ES"               tau     average of the quantiles above tau (Expected Shortfall)
    "Extremile"        tau'    weighted average of all quantiles, weight r * u^(r-1)
    "Expectile"        delta   balance point between expected excess and expected surplus

What the file contains
----------------------
    1. Weights d(u) of ES and the extremile                     (thesis, Table 2)
    2. Estimators of the four measures                          (thesis, Section 3.2)
    3. Asymptotic standard errors                               (thesis, Theorem 3.6)
    4. One common interface: estimate(), estimate_and_se()
    5. Matching: the level at which a measure equals capital C  (thesis, Section 3.3)
    6. Reliability rule: at least 10 observations above C       (thesis, Section 3.6)
    7. Hill estimator of the tail index                         (thesis, Section 5.2)

Notation
--------
    xs      sample of losses SORTED from smallest to largest, X_(1) <= ... <= X_(n)
    n       sample size
    u_i     i / (n + 1), the position of the i-th smallest loss inside (0, 1)
    C       capital, in the units of the losses
    s.e.    standard error = estimated standard deviation of the estimator

IMPORTANT: every function expects a sorted sample. Use np.sort(x) first.

Main source: Debrauwer, Gijbels & Herrmann (2025), "On a general class of
functionals", Electronic Journal of Statistics 19 - called "the paper" below.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

MEASURES = ["VaR", "ES", "Extremile", "Expectile"]   # order used in all tables and figures
Z95 = 1.96                # 97.5% quantile of N(0,1): half-width of a 95% interval in s.e.
MIN_TAIL_OBS = 10         # reliability rule, see is_reliable()


# ===========================================================================
# 1. WEIGHTS d(u) OF THE DISTORTION MEASURES (thesis, Table 2)
#    A distortion measure is a weighted average of the sorted losses. The weight
#    of a loss depends only on its position u in the sorted sample (0 = smallest
#    loss, 1 = largest loss).
# ===========================================================================
def positions(n):
    """Positions u_i = i / (n + 1), i = 1, ..., n.
    Dividing by n + 1 (not n) keeps every position strictly between 0 and 1."""
    return np.arange(1, n + 1) / (n + 1)


def weight_es(u, tau):
    """ES weight: 0 below the level tau, constant 1 / (1 - tau) above it."""
    return np.where(u > tau, 1.0 / (1.0 - tau), 0.0)


def weight_extremile(u, tau):
    """Extremile weight r * u^(r-1) with r = ln(1/2) / ln(tau), for tau >= 1/2.
    The weight grows smoothly towards the largest losses. If r is an integer,
    the extremile is the expected maximum of r independent losses."""
    r = np.log(0.5) / np.log(tau)
    return r * u ** (r - 1.0)


WEIGHT = {"ES": weight_es, "Extremile": weight_extremile}


# ===========================================================================
# 2. ESTIMATORS (thesis, Section 3.2)
# ===========================================================================
def weighted_mean(xs, weight, level):
    """Estimator of ES and the extremile, thesis eq. (4):
           sum_i d(u_i) X_(i)  /  sum_i d(u_i)."""
    w = weight(positions(len(xs)), level)
    return np.sum(w * xs) / np.sum(w)


def var_estimate(xs, p):
    """Estimator of VaR: the empirical quantile, linearly interpolated between
    the points (u_i, X_(i)). Interpolation makes it continuous in p, so any
    capital between two observations can be matched exactly."""
    return float(np.interp(p, positions(len(xs)), xs))


def expectile_estimate(xs, delta):
    """Estimator of the expectile: the root c of
           delta * mean((X - c)+)  =  (1 - delta) * mean((c - X)+),
    where (y)+ = max(y, 0). The left side falls and the right side rises in c,
    so the root is unique; it always lies between the smallest and largest loss."""
    def balance(c):
        excess = np.mean(np.maximum(xs - c, 0))      # average loss above c
        surplus = np.mean(np.maximum(c - xs, 0))     # average amount left over below c
        return delta * excess - (1 - delta) * surplus
    return brentq(balance, xs[0], xs[-1], xtol=1e-12)


# ===========================================================================
# 3. ASYMPTOTIC STANDARD ERRORS (thesis, Theorem 3.6)
#    Each s.e. is sigma / sqrt(n), with the unknown distribution F in the
#    variance formula replaced by the empirical distribution of the sample.
# ===========================================================================
def weighted_sum_se(xs, weight, level):
    """S.e. of (1/n) sum_i d(u_i) X_(i): thesis eq. (5), eq. (18) of the paper,
           sigma^2 = double integral of d(u) d(v) [min(u,v) - u v] dQ(u) dQ(v).

    With the empirical distribution the integral becomes a double sum over the
    gaps between neighbouring losses, X_(i+1) - X_(i). On that gap the empirical
    distribution function equals F_i = i / n. With a_i = d(u_i) * gap_i,
           sigma^2 = sum_ij a_i a_j min(F_i, F_j)  -  (sum_i a_i F_i)^2.
    Because F_i increases in i, the double sum can be computed in O(n) steps."""
    n = len(xs)
    i = np.arange(1, n)
    F = i / n                                          # empirical distribution on each gap
    a = weight(i / (n + 1), level) * np.diff(xs)       # weight times gap
    a_after = np.concatenate([np.cumsum(a[::-1])[::-1][1:], [0.0]])   # sum of a_j, j > i
    double_sum = np.sum(F * a * (a + 2 * a_after))     # sum_ij a_i a_j min(F_i, F_j)
    sigma2 = double_sum - np.sum(a * F) ** 2
    return np.sqrt(max(sigma2, 0.0) / n)


def weighted_mean_se(xs, weight, level):
    """S.e. of weighted_mean(). That estimator divides by the average weight, so
    its s.e. is the s.e. above divided by the same number."""
    return weighted_sum_se(xs, weight, level) / np.mean(weight(positions(len(xs)), level))


def expectile_se(xs, delta, estimate=None):
    """S.e. of the expectile, Theorem 3.6 part 3:
           sigma^2 = mean(I^2) / [delta (1 - F(e)) + (1 - delta) F(e)]^2,
    where e is the expectile and I = delta (X - e) for losses above e and
    (1 - delta)(X - e) for losses below e.
    `estimate` can be passed in when it is already known (saves time)."""
    e = expectile_estimate(xs, delta) if estimate is None else estimate
    influence = np.where(xs >= e, delta * (xs - e), -(1 - delta) * (e - xs))
    F = np.mean(xs <= e)
    denominator = delta * (1 - F) + (1 - delta) * F
    return np.sqrt(np.mean(influence ** 2) / denominator ** 2 / len(xs))


# ---- VaR: sigma^2 = p (1 - p) / f(q)^2 ------------------------------------
# The variance needs the density f at the quantile q. How f is estimated decides
# whether the interval works at all (thesis, Chapter 4 and Section 6.3), so three
# density estimates are available.
def _gaussian_kernel_density(xs, x0, h):
    """Kernel density estimate at the point x0 with bandwidth h."""
    return np.mean(np.exp(-0.5 * ((x0 - xs) / h) ** 2)) / (h * np.sqrt(2 * np.pi))


def _silverman_bandwidth(xs):
    """Silverman's rule of thumb: 0.9 * min(s.d., IQR / 1.34) * n^(-1/5)."""
    iqr = np.subtract(*np.percentile(xs, [75, 25]))
    return 0.9 * min(xs.std(ddof=1), iqr / 1.34) * len(xs) ** (-0.2)


def density_silverman(xs, x0):
    """Kernel density at x0 with Silverman's bandwidth (shrinks as n grows)."""
    return _gaussian_kernel_density(xs, x0, _silverman_bandwidth(xs))


def density_paper_rule(xs, x0, min_share=0.10):
    """Density rule of the paper (its Section 6; thesis eq. (7)-(8)): Silverman's
    bandwidth, enlarged until at least 10% of all losses lie within one bandwidth
    of x0. In the tail this window reaches far towards the centre, where losses are
    much more frequent. The density comes out too high and the VaR interval too
    narrow, for every n: this is what Theorem 4.1 of the thesis proves."""
    k = int(np.ceil(min_share * len(xs))) - 1
    distance_to_10_percent = np.partition(np.abs(xs - x0), k)[k]
    h = max(_silverman_bandwidth(xs), distance_to_10_percent)
    return _gaussian_kernel_density(xs, x0, h)


def var_se_paper_rule(xs, p):
    """S.e. of VaR with the paper's density rule (too small, see above)."""
    return np.sqrt(p * (1 - p) / len(xs)) / density_paper_rule(xs, var_estimate(xs, p))


def var_se_hall_sheather(xs, p):
    """S.e. of VaR with the Hall-Sheather (1988) estimate - USED IN THE THESIS.
    Instead of f it estimates 1/f = dQ/dp by the slope of the empirical quantile
    function, [VaR(p + h) - VaR(p - h)] / (2h). The bandwidth h shrinks like
    n^(-1/3), so the window stays local and the interval has the right coverage
    in large samples (thesis, Corollary 4.3 and Table 6)."""
    n = len(xs)
    q = norm.ppf(p)
    h = n ** (-1 / 3) * norm.ppf(0.975) ** (2 / 3) \
        * (1.5 * norm.pdf(q) ** 2 / (2 * q ** 2 + 1)) ** (1 / 3)
    lo, hi = max(p - h, 1 / (n + 1)), min(p + h, n / (n + 1))     # stay inside the sample
    one_over_f = (var_estimate(xs, hi) - var_estimate(xs, lo)) / (hi - lo)
    return np.sqrt(p * (1 - p) / n) * one_over_f


# ===========================================================================
# 4. ONE INTERFACE FOR THE FOUR MEASURES
# ===========================================================================
def estimate(name, xs, level):
    """Estimate of the measure `name` at its own level."""
    if name == "VaR":
        return var_estimate(xs, level)
    if name == "Expectile":
        return expectile_estimate(xs, level)
    return weighted_mean(xs, WEIGHT[name], level)


def estimate_and_se(name, xs, level, var_se=var_se_hall_sheather):
    """Estimate and its asymptotic s.e. The 95% interval is estimate +- Z95 * s.e.
    `var_se` selects the density estimate for VaR (default: Hall-Sheather)."""
    if name == "VaR":
        return var_estimate(xs, level), var_se(xs, level)
    if name == "Expectile":
        e = expectile_estimate(xs, level)
        return e, expectile_se(xs, level, e)
    return (weighted_mean(xs, WEIGHT[name], level),
            weighted_mean_se(xs, WEIGHT[name], level))


# ===========================================================================
# 5. EQUAL CAPITAL (thesis, Section 3.3)
#    The measures are compared at the same capital C, not at the same level.
#    Each measure increases in its level, so exactly one level gives C.
# ===========================================================================
def match_level(name, xs, C):
    """Level at which the measure `name`, estimated from xs, equals the capital C.
    Returns None if no level reaches C (possible only in very small samples)."""
    n = len(xs)
    if not xs[0] <= C <= xs[-1]:
        return None
    if name == "VaR":                      # the inverse of var_estimate()
        return float(np.interp(C, xs, positions(n)))
    # search interval: lowest level (where the measure is the mean) to the highest usable
    lo, hi = {"ES": (0.0, n / (n + 1) - 1e-9),     # above n/(n+1) no loss has weight
              "Extremile": (0.5, 0.99999),
              "Expectile": (0.5, 1 - 1e-10)}[name]

    def gap(level):
        return estimate(name, xs, level) - C
    if gap(lo) > 0 or gap(hi) < 0:
        return None
    return brentq(gap, lo, hi, xtol=1e-12)


# ===========================================================================
# 6. RELIABILITY RULE (thesis, Section 3.6)
# ===========================================================================
def observations_above(xs, value):
    """Number of losses larger than `value`."""
    return int(np.sum(xs > value))


def is_reliable(xs, value):
    """One rule for all four measures: a result is used only if at least
    MIN_TAIL_OBS = 10 losses lie above the capital. With fewer losses every
    estimate depends on a handful of observations."""
    return observations_above(xs, value) >= MIN_TAIL_OBS


# ===========================================================================
# 7. TAIL INDEX
# ===========================================================================
def hill(xs, k):
    """Hill (1975) estimate of the tail index from the k largest losses:
           1 / ( mean of ln X over the k largest  -  ln X_(n-k) ).
    A smaller tail index means a heavier tail; the variance is finite only if
    the index is above 2."""
    largest_first = xs[::-1]
    return 1.0 / (np.mean(np.log(largest_first[:k])) - np.log(largest_first[k]))
