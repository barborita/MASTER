"""
SIMULATION STUDY - statistical price of risk measures with known truth
======================================================================
Companion to the storm analysis (thesis_analysis.py). Self-contained: it does
not need the NOAA data or any other file.

Why simulate: on real data the true risk measures are unknown, so precision
can only be *estimated*. Here samples are drawn from distributions whose true
values are known exactly, so the real precision, bias and the actual coverage
of the confidence intervals can be measured.

PART A  Replication of Danielsson & Zhou (2016), Table 1
        Student-t losses, VaR and ES at the same level, ratio estimate / truth.
        Checks the simulation code against published numbers.
PART B  Main grid, matched capital (the thesis question)
        Pareto losses with tail index a in {4, 3, 2.5, 2.2, 2},
        sample sizes n in {200, 1000, 5000},
        capital = true ES at tau in {0.80, 0.90, 0.95, 0.975, 0.99}.
        Each measure (VaR, ES, extremile, expectile) is set to the TRUE level
        that gives that capital; then for R samples we record
          true relative width : spread of the R estimates around the truth
                                (2.5%-97.5% quantiles) / true capital
          bias                : mean estimate / truth - 1
          formula coverage    : share of the paper's 95% intervals that
                                contain the truth (should be 95%)
          formula width       : average relative width the formula reports
PART C  (optional, slow) bootstrap coverage on a subset of settings

Outputs (in this script's folder):
  sim_dz_table1.csv                      Part A
  sim_grid.csv                           Part B (one row per setting x measure)
  sim_bootstrap.csv                      Part C
  sim_price_n{200,1000,5000}.pdf/.png    true statistical price, one panel per a
  sim_coverage.pdf/.png                  coverage of the paper's intervals

Results are saved after every setting, so an interrupted run resumes where it
stopped. Delete the CSVs to start from scratch.
Run long jobs with:   caffeinate -i python3 simulation.py
Requirements:         pip install numpy pandas scipy matplotlib
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.integrate import quad
from scipy.stats import t as student_t
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).parent
Z = 1.96

# --------------------------- settings --------------------------------------
QUICK_TEST = False        # True: tiny run (R = 100) to check everything works
R = 100 if QUICK_TEST else 2000
ALPHAS = [4.0, 3.0, 2.5, 2.2, 2.0]
NS = [200, 1000, 5000]
LEVELS = [0.80, 0.90, 0.95, 0.975, 0.99]

DZ_S = 200 if QUICK_TEST else 10_000          # D&Z used 2*10^7; 10^4 is enough
DZ_SETTINGS = [(n, nu, p) for n in (300, 1000, 12_500) for nu in (2.5, 5.0)
               for p in (0.99, 0.90)]

RUN_BOOTSTRAP = True        # Part C (about an hour; set False to skip)
BOOT_R, BOOT_B = (30, 50) if QUICK_TEST else (300, 300)
BOOT_SETTINGS = [(a, n, lev) for a in (3.0, 2.5) for n in (200, 1000)
                 for lev in (0.90, 0.95)]

WORKERS = max(1, (os.cpu_count() or 2) - 2)   # leave two cores free
MEASURES_ORDER = ["VaR", "ES", "Extremile", "Expectile"]


# ===========================================================================
# ESTIMATORS AND STANDARD ERRORS (same as thesis_analysis.py, validated there)
# ===========================================================================
def positions(n):
    return np.arange(1, n + 1) / (n + 1)


def d_ES(u, t):
    return np.where(u > t, 1.0 / (1.0 - t), 0.0)


def d_extremile(u, t):                       # t >= 0.5
    r = np.log(0.5) / np.log(t)
    return r * u ** (r - 1.0)


def e_M(xs, d, t):
    w = d(positions(len(xs)), t)
    return np.sum(w * xs) / np.sum(w)


def se_eq18(xs, d, t):
    n = len(xs)
    i = np.arange(1, n)
    F = i / n
    a = d(i / (n + 1), t) * np.diff(xs)
    after = np.concatenate([np.cumsum(a[::-1])[::-1][1:], [0.0]])
    s_min = np.sum(F * a * (a + 2 * after))
    return np.sqrt(max(s_min - np.sum(a * F) ** 2, 0.0) / n)


def se_eM(xs, d, t):
    return se_eq18(xs, d, t) / np.mean(d(positions(len(xs)), t))


def var_est(xs, p):
    return float(np.interp(p, positions(len(xs)), xs))


def kde_at(xs, t0, min_share=0.10):
    n = len(xs)
    iqr = np.subtract(*np.percentile(xs, [75, 25]))
    h = 0.9 * min(xs.std(ddof=1), iqr / 1.34) * n ** (-0.2)
    h = max(h, np.partition(np.abs(xs - t0), int(np.ceil(min_share * n)) - 1)
            [int(np.ceil(min_share * n)) - 1])
    return np.mean(np.exp(-0.5 * ((t0 - xs) / h) ** 2)) / (h * np.sqrt(2 * np.pi))


def var_se(xs, p):
    return np.sqrt(p * (1 - p) / len(xs)) / kde_at(xs, var_est(xs, p))


def expectile_est(xs, delta):
    g = lambda c: delta * np.mean(np.maximum(xs - c, 0)) \
        - (1 - delta) * np.mean(np.maximum(c - xs, 0))
    return brentq(g, xs[0], xs[-1], xtol=1e-12)


def expectile_se(xs, delta, t0=None):
    t0 = expectile_est(xs, delta) if t0 is None else t0
    I = np.where(xs >= t0, delta * (xs - t0), -(1 - delta) * (t0 - xs))
    F = np.mean(xs <= t0)
    return np.sqrt(np.mean(I ** 2) / (delta * (1 - F) + (1 - delta) * F) ** 2 / len(xs))


def estimate_and_se(name, xs, p):
    """Estimate and its asymptotic s.e. for a SORTED sample xs."""
    if name == "VaR":
        return var_est(xs, p), var_se(xs, p)
    if name == "ES":
        return e_M(xs, d_ES, p), se_eM(xs, d_ES, p)
    if name == "Extremile":
        return e_M(xs, d_extremile, p), se_eM(xs, d_extremile, p)
    t0 = expectile_est(xs, p)
    return t0, expectile_se(xs, p, t0)


def estimate_only(name, xs, p):
    if name == "VaR":
        return var_est(xs, p)
    if name == "ES":
        return e_M(xs, d_ES, p)
    if name == "Extremile":
        return e_M(xs, d_extremile, p)
    return expectile_est(xs, p)


# ===========================================================================
# PARETO(a) ON [1, inf): TRUE VALUES AND MATCHED PARAMETERS
# ===========================================================================
def pareto_q(u, a):
    return (1 - u) ** (-1 / a)


def true_es(t, a):
    return a / (a - 1) * pareto_q(t, a)


def true_extremile(t, a):
    r = np.log(0.5) / np.log(t)
    # substitute u = 1 - s: integrand r (1-s)^(r-1) s^(-1/a), integrable at s = 0
    return quad(lambda s: r * (1 - s) ** (r - 1) * s ** (-1 / a), 0, 1,
                limit=500, points=[1e-6, 1e-4, 1e-2])[0]


def true_expectile(delta, a):
    mean = a / (a - 1)
    up = lambda c: c ** (1 - a) / (a - 1)                     # E[(X-c)+], c >= 1
    return brentq(lambda c: delta * up(c) - (1 - delta) * (c - mean + up(c)), 1.0, 1e9)


def true_param(name, capital, a):
    """Each measure's TRUE parameter giving the target capital."""
    if name == "VaR":
        return 1 - capital ** (-a)
    if name == "ES":
        return brentq(lambda t: true_es(t, a) - capital, 1e-9, 1 - 1e-12)
    if name == "Extremile":
        hi = 0.99999
        while true_extremile(hi, a) < capital:
            hi = 1 - (1 - hi) / 10
        return brentq(lambda t: true_extremile(t, a) - capital, 0.5, hi, xtol=1e-12)
    return brentq(lambda d: true_expectile(d, a) - capital, 0.5, 1 - 1e-12, xtol=1e-14)


# ===========================================================================
# PART A - DANIELSSON & ZHOU (2016) TABLE 1
# ===========================================================================
def true_t_var_es(nu, p):
    q = student_t.ppf(p, nu)
    es = student_t.pdf(q, nu) / (1 - p) * (nu + q ** 2) / (nu - 1)
    return q, es


def dz_one(setting):
    n, nu, p = setting
    rng = np.random.default_rng([int(n), int(nu * 10), int(p * 100)])
    q_true, es_true = true_t_var_es(nu, p)
    k = min(max(int(np.ceil(p * (n + 1))), 1), n)            # paper's (n+1) quantile
    v_ratio, e_ratio = [], []
    chunk = max(1, 2_000_000 // n)
    done = 0
    while done < DZ_S:
        m = min(chunk, DZ_S - done)
        xs = np.sort(student_t.rvs(nu, size=(m, n), random_state=rng), axis=1)
        v_ratio.append(xs[:, k - 1] / q_true)
        w = d_ES(positions(n), p)
        e_ratio.append((xs @ w) / w.sum() / es_true)
        done += m
    v, e = np.concatenate(v_ratio), np.concatenate(e_ratio)
    row = dict(n=n, nu=nu, p=p)
    for name, r_ in (("VaR", v), ("ES", e)):
        row[f"{name}_se"] = r_.std()
        row[f"{name}_lo"], row[f"{name}_hi"] = np.percentile(r_, [0.5, 99.5])
    row["more_precise"] = "VaR" if row["VaR_se"] < row["ES_se"] else "ES"
    return row


DZ_PUBLISHED = {  # (n, nu, p): (VaR se, ES se) from their Table 1
    (300, 2.5, 0.99): (0.33, 0.56), (300, 2.5, 0.90): (0.11, 0.20),
    (300, 5.0, 0.99): (0.18, 0.22), (300, 5.0, 0.90): (0.09, 0.10),
    (1000, 2.5, 0.99): (0.15, 0.31), (1000, 2.5, 0.90): (0.06, 0.11),
    (1000, 5.0, 0.99): (0.09, 0.12), (1000, 5.0, 0.90): (0.05, 0.05),
    (12500, 2.5, 0.99): (0.04, 0.09), (12500, 2.5, 0.90): (0.02, 0.03),
    (12500, 5.0, 0.99): (0.02, 0.03), (12500, 5.0, 0.90): (0.01, 0.02),
}


def part_a():
    path = HERE / "sim_dz_table1.csv"
    if path.exists():
        res = pd.read_csv(path)
    else:
        with ProcessPoolExecutor(WORKERS) as ex:
            res = pd.DataFrame(list(ex.map(dz_one, DZ_SETTINGS)))
        res.to_csv(path, index=False)
    banner(f"PART A - DANIELSSON & ZHOU (2016) TABLE 1, S = {DZ_S} per setting")
    print(f"{'n':>6}{'nu':>5}{'p':>6} | {'VaR se':>7}{'(paper)':>8} {'99% interval':>14}"
          f" | {'ES se':>6}{'(paper)':>8} {'99% interval':>14} | more precise")
    for _, r_ in res.iterrows():
        pv, pe = DZ_PUBLISHED[(int(r_.n), r_.nu, r_.p)]
        vi = f"[{r_.VaR_lo:.2f}, {r_.VaR_hi:.2f}]"
        ei = f"[{r_.ES_lo:.2f}, {r_.ES_hi:.2f}]"
        print(f"{int(r_.n):>6}{r_.nu:>5}{r_.p:>6} | {r_.VaR_se:>7.2f}{pv:>8.2f} {vi:>14}"
              f" | {r_.ES_se:>6.2f}{pe:>8.2f} {ei:>14} | {r_.more_precise}")
    print("se = standard deviation of estimate/truth; interval = 0.5% and 99.5% quantiles")


# ===========================================================================
# PART B - MAIN GRID AT MATCHED CAPITAL
# ===========================================================================
def grid_one(setting):
    a, n, lev = setting
    rng = np.random.default_rng([int(a * 10), n, int(lev * 1000)])
    capital = true_es(lev, a)
    params = {m: true_param(m, capital, a) for m in MEASURES_ORDER}
    est = {m: np.empty(R) for m in MEASURES_ORDER}
    se = {m: np.empty(R) for m in MEASURES_ORDER}
    chunk = max(1, 1_000_000 // n)
    for start in range(0, R, chunk):
        m_ = min(chunk, R - start)
        xs_all = np.sort(pareto_q(rng.random((m_, n)), a), axis=1)
        for j, xs in enumerate(xs_all):
            for m in MEASURES_ORDER:
                est[m][start + j], se[m][start + j] = estimate_and_se(m, xs, params[m])
    rows = []
    for m in MEASURES_ORDER:
        e, s = est[m], se[m]
        lo, hi = np.percentile(e, [2.5, 97.5])
        rows.append(dict(alpha=a, n=n, level=lev, capital=capital, measure=m,
                         param=params[m],
                         true_rel_width=(hi - lo) / capital,
                         bias=e.mean() / capital - 1,
                         formula_coverage=np.mean(np.abs(e - capital) <= Z * s),
                         formula_rel_width=np.mean(2 * Z * s) / capital,
                         obs_above=n * (1 - params["VaR"])))
    return rows


def part_b():
    path = HERE / "sim_grid.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    todo = [(a, n, lev) for n in NS for a in ALPHAS for lev in LEVELS
            if done.empty or done[(done.alpha == a) & (done.n == n)
                                  & (done.level == lev)].empty]
    banner(f"PART B - MAIN GRID: {len(todo)} settings to run, R = {R}, {WORKERS} workers")
    if todo:
        with ProcessPoolExecutor(WORKERS) as ex:
            for k, rows in enumerate(ex.map(grid_one, todo), 1):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done.to_csv(path, index=False)          # save after every setting
                a, n, lev = todo[k - 1]
                print(f"  [{k}/{len(todo)}] a = {a}, n = {n}, ES-{lev} done")
    res = done.sort_values(["n", "alpha", "level"])
    for n in NS:
        sub = res[res.n == n]
        print(f"\nn = {n}: TRUE relative width at matched capital "
              "(lowest = most precise; coverage of the formula interval in brackets)")
        tab = sub.assign(cell=[f"{w:.0%} ({c:.0%})" for w, c in
                               zip(sub.true_rel_width, sub.formula_coverage)])
        print(tab.pivot_table(index=["alpha", "level"], columns="measure", values="cell",
                              aggfunc="first")[MEASURES_ORDER].to_string())
    return res


# ===========================================================================
# PART C - BOOTSTRAP COVERAGE ON A SUBSET (slow)
# ===========================================================================
def boot_one(setting):
    a, n, lev = setting
    rng = np.random.default_rng([int(a * 10), n, int(lev * 1000), 7])
    capital = true_es(lev, a)
    params = {m: true_param(m, capital, a) for m in MEASURES_ORDER}
    hits = {m: 0 for m in MEASURES_ORDER}
    widths = {m: [] for m in MEASURES_ORDER}
    for _ in range(BOOT_R):
        x = pareto_q(rng.random(n), a)
        boots = np.sort(x[rng.integers(0, n, (BOOT_B, n))], axis=1)
        for m in MEASURES_ORDER:
            b = np.array([estimate_only(m, s, params[m]) for s in boots])
            lo, hi = np.percentile(b, [2.5, 97.5])
            hits[m] += lo <= capital <= hi
            widths[m].append((hi - lo) / capital)
    return [dict(alpha=a, n=n, level=lev, measure=m, boot_coverage=hits[m] / BOOT_R,
                 boot_rel_width=np.mean(widths[m])) for m in MEASURES_ORDER]


def part_c(grid):
    path = HERE / "sim_bootstrap.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    todo = [s for s in BOOT_SETTINGS if done.empty or done[
        (done.alpha == s[0]) & (done.n == s[1]) & (done.level == s[2])].empty]
    banner(f"PART C - BOOTSTRAP COVERAGE: {len(todo)} settings, "
           f"{BOOT_R} samples x {BOOT_B} resamples")
    if todo:
        with ProcessPoolExecutor(WORKERS) as ex:
            for k, rows in enumerate(ex.map(boot_one, todo), 1):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done.to_csv(path, index=False)
                print(f"  [{k}/{len(todo)}] {todo[k - 1]} done")
    merged = done.merge(grid[["alpha", "n", "level", "measure", "formula_coverage",
                              "true_rel_width"]], on=["alpha", "n", "level", "measure"])
    print(f"\n{'a':>4}{'n':>6}{'level':>7}  {'measure':<10}{'true width':>11}"
          f"{'formula cov.':>14}{'bootstrap cov.':>16}")
    for _, r_ in merged.sort_values(["alpha", "n", "level"]).iterrows():
        print(f"{r_.alpha:>4}{int(r_.n):>6}{r_.level:>7}  {r_.measure:<10}"
              f"{r_.true_rel_width:>11.0%}{r_.formula_coverage:>14.0%}{r_.boot_coverage:>16.0%}")


# ===========================================================================
# FIGURES (Vilnius University colours)
# ===========================================================================
VU_BURGUNDY, VU_PINK = "#78003F", "#E64164"
VU_DARK_GREY, VU_LIGHT_GREY, VU_MID_GREY = "#414141", "#DCDCDC", "#8C8C8C"
LOOK = {"VaR": dict(color=VU_MID_GREY, marker="D"),
        "ES": dict(color=VU_BURGUNDY, marker="o"),
        "Extremile": dict(color=VU_PINK, marker="s"),
        "Expectile": dict(color=VU_DARK_GREY, marker="v")}
SHOW_TITLES = True


def banner(text, width=78):
    print("\n" + "=" * width + f"\n{text}\n" + "=" * width)


def vu_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 11, "text.color": VU_DARK_GREY,
        "axes.labelcolor": VU_DARK_GREY, "axes.edgecolor": VU_DARK_GREY,
        "xtick.color": VU_DARK_GREY, "ytick.color": VU_DARK_GREY,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": VU_LIGHT_GREY, "lines.linewidth": 2.2, "lines.markersize": 6,
        "legend.frameon": False, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=300)
    print(f"saved {HERE / name}.pdf and .png")


def figure_price(res, n):
    sub = res[res.n == n]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True)
    axes = axes.ravel()
    alphas = sorted(sub.alpha.unique(), reverse=True)
    for ax in axes[len(alphas):-1]:
        ax.axis("off")                        # unused panels (only in a quick test)
    for ax, a in zip(axes, alphas):
        s = sub[sub.alpha == a]
        for m in MEASURES_ORDER:
            sm = s[s.measure == m].sort_values("level")
            ax.plot(range(len(sm)), sm.true_rel_width, label=m, **LOOK[m])
        ax.set_title(f"Tail index a = {a:g}" + ("  (variance infinite)" if a <= 2 else ""),
                     loc="left", fontweight="bold")
        levs = sorted(s.level.unique())
        ax.set_xticks(range(len(levs)))
        ax.set_xticklabels([f"ES-{l * 100:g}" for l in levs])
        ax.tick_params(labelbottom=True, labelleft=True)
        ax.set_xlabel("Capital level (true ES at this level)")
        ax.set_ylabel("True relative width (95%)")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[0].legend(loc="upper left")
    ax = axes[-1]
    ax.axis("off")
    ax.text(0.02, 0.95,
            "How to read this figure\n\n"
            "Losses are simulated from a Pareto distribution\n"
            "with tail index a (smaller a = heavier tail).\n\n"
            "At each capital level, all four measures are set\n"
            "to the level that gives exactly the TRUE capital.\n\n"
            f"Vertical axis: spread of {R} estimates around the\n"
            "truth (2.5%-97.5%), relative to the capital.\n"
            "Lower = the measure pins down the capital\n"
            "more precisely. No formula is involved.",
            transform=ax.transAxes, va="top", fontsize=9.5, linespacing=1.35)
    if SHOW_TITLES:
        fig.suptitle(f"True statistical price at matched capital, n = {n}",
                     color=VU_BURGUNDY, fontweight="bold")
    fig.tight_layout()
    save(fig, f"sim_price_n{n}")


def figure_coverage(res):
    fig, axes = plt.subplots(1, len(NS), figsize=(13, 4.5), sharey=True)
    lev = 0.95
    for ax, n in zip(axes, NS):
        s = res[(res.n == n) & (res.level == lev)]
        for m in MEASURES_ORDER:
            sm = s[s.measure == m].sort_values("alpha", ascending=False)
            ax.plot(sm.alpha, sm.formula_coverage, label=m, **LOOK[m])
        ax.axhline(0.95, color=VU_DARK_GREY, lw=1, ls="--")
        ax.text(s.alpha.max(), 0.955, "nominal 95%", fontsize=8.5, ha="left", va="bottom")
        ax.invert_xaxis()
        ax.set_title(f"n = {n}", loc="left", fontweight="bold")
        ax.set_xlabel("Tail index a  (heavier tail →)")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.tick_params(labelleft=True)
    axes[0].set_ylabel(f"Coverage of the paper's 95% interval (ES-{lev * 100:g} capital)")
    axes[0].legend(loc="lower left")
    if SHOW_TITLES:
        fig.suptitle("Do the framework's asymptotic intervals hold? (share containing the truth)",
                     color=VU_BURGUNDY, fontweight="bold")
    fig.tight_layout()
    save(fig, "sim_coverage")


# ===========================================================================
# RUN
# ===========================================================================
if __name__ == "__main__":
    if QUICK_TEST:
        ALPHAS[:], NS[:], LEVELS[:] = [3.0, 2.5], [200, 1000], [0.90, 0.95]
    part_a()
    grid = part_b()
    if RUN_BOOTSTRAP:
        part_c(grid)
    vu_style()
    banner("FIGURES")
    for n in sorted(grid.n.unique()):
        figure_price(grid, n)
    figure_coverage(grid)
    plt.show()