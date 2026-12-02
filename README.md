# Master thesis: risk measures at equal capital

Comparing the estimation precision of VaR, ES, the extremile and the expectile
(meanimile class of Debrauwer, Gijbels & Herrmann 2025) when all four require the
same capital.

Thesis: „Minimilių klasės rizikos matų įvertinimo tikslumo palyginimas esant vienodam
kapitalui" (Vilnius University, Faculty of Mathematics and Informatics, 2026).
Author: Barbora Čeponytė. Supervisor: Dr. Martynas Manstavičius.

## Folders

| Folder | Contents |
|---|---|
| `0. data/` | Input data: NOAA billion-dollar disasters (`events-US-1980-2024-Q4.csv`), S&P 500 daily closes (`sp500_daily_2000_2024.csv`, `sp500_daily_2000_2026Q3.csv`) and the download note |
| `1. thesis scripts/` | All analysis scripts except the simulation |
| `2. results/storms/` | Severe-storm analysis: matched-capital sweep, matched levels, figures |
| `2. results/sp500/` | S&P 500: GARCH fit, diagnostics, matched-capital sweep, Basel pair, subsamples |
| `2. results/basel/` | Basel pair (VaR-99 vs ES-97.5) with known truth |
| `2. results/robustness/` | Bootstrap bias, Hill bands, quantile definitions, GJR-GARCH |
| `2. results/checks/` | Printout reproducing every number in the text not made by the main scripts |
| `3. simulation/` | `simulation.py` and all its results (Pareto and Student-t), and `var_coverage_limit.py` (the theorem's VaR coverage limit: table and example figure) |
| `graphs_lt/` | Lithuanian copies of every figure (used in the thesis) |

## Run order

All scripts find their folders themselves; run them from anywhere.

1. `1. thesis scripts/yahoo_finance_data.py` - only to re-download the S&P 500 data
2. `1. thesis scripts/Master_thesis_code.py` - storms (1-2 min)
3. `3. simulation/simulation.py` - simulation (hours on the first run; afterwards it
   only redraws the figures from the saved CSVs)
4. `3. simulation/var_coverage_limit.py` - the theorem's VaR coverage limit and its figure, needs 3
5. `1. thesis scripts/financial_analysis.py` - S&P 500 (about 15 min)
6. `1. thesis scripts/basel_pair_sim.py` - Basel pair with known truth (a few min)
7. `1. thesis scripts/robustness.py` - needs 2, 3 and 5 (about 15 min)
8. `1. thesis scripts/checks.py` - needs 5

`lt_figures.py` is not run directly: it makes the Lithuanian figures for the others.

Requirements: `pip install numpy pandas scipy matplotlib arch statsmodels yfinance`
