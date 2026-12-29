# Comparing the Estimation Precision of VaR, ES, Extremiles and Expectiles at Equal Capital

Code, data and results of the master's thesis
**„VaR, ES, ekstremilių ir ekspektilių įvertinimo tikslumo palyginimas esant vienodam kapitalui“**
Vilnius University, Faculty of Mathematics and Informatics, 2027.
Author: Barbora Čeponytė. Supervisor: Dr. Martynas Manstavičius.

## What the thesis asks

A risk measure turns a sample of losses into one number, the required capital. Four measures are
compared: Value-at-Risk (VaR), Expected Shortfall (ES), the extremile and the expectile. At the
same level they give different amounts of capital, so their precision cannot be compared directly.
Here each measure is first set to the level at which **all four require the same capital *C***.
The comparison is then fair, and the question is:

> Which measure estimates the same capital most precisely, that is, has the narrowest 95%
> confidence interval relative to *C*?

The comparison is made on severe storms in the USA (203 losses, heavy tail), in a simulation where
the true values are known, and on daily losses of the S&P 500 index (6724 GARCH residuals).

## Where to start reading

1. `1. thesis scripts/risk_measures.py` holds every formula: the four estimators, their standard
   errors, and the search for the level that gives the capital *C*. All other scripts use it.
2. `1. thesis scripts/storm_analysis.py`, Part 4, is the simplest application of the method.
3. The tables below show which script and which file belong to each table and figure of the thesis.

Every script begins with a description of its question, its parts, the thesis sections and tables
they belong to, and the files it writes.

## Folders

| Folder | Contents |
|---|---|
| `0. data/` | Input data (see [Data](#data)) |
| `1. thesis scripts/` | Shared functions and the analyses of the storms and the S&P 500 |
| `2. results/` | Results of these scripts: `storms`, `sp500`, `basel`, `robustness`, `checks` |
| `3. simulation/` | Scripts and results of the simulation study |
| `graphs_lt/` | All figures with Lithuanian text, as used in the thesis |

In each results folder the `*_output.txt` file contains everything the script printed, the `.csv`
files contain the unrounded numbers, and the `.tex` files are English drafts of the tables.

## Scripts

| Order | Script | What it does | Run time* |
|---|---|---|---|
| shared | `1. thesis scripts/risk_measures.py` | Estimators, standard errors, equal-capital matching | – |
| shared | `1. thesis scripts/output_tools.py` | Folders, figure style, saving of tables and figures | – |
| shared | `1. thesis scripts/lt_figures.py` | Translates the figures into Lithuanian | – |
| optional | `1. thesis scripts/yahoo_finance_data.py` | Downloads the S&P 500 data again | seconds |
| 1 | `1. thesis scripts/storm_analysis.py` | Severe storms (Chapter 5) | 1 min |
| 2 | `1. thesis scripts/financial_analysis.py` | S&P 500: GARCH model and equal capital (Chapter 7) | 2 min |
| 3 | `1. thesis scripts/basel_pair_sim.py` | VaR 0.99 against ES 0.975 with known truth (Section 7.6) | 2 min |
| 4 | `3. simulation/simulation.py` | Simulation study (Chapter 6) | seconds; 2 min if everything is computed again |
| 5 | `3. simulation/var_coverage_limit.py` | Limit of Theorem 4.1 for Pareto losses (Chapter 4) | seconds |
| 6 | `3. simulation/simulation_figures.py` | Figures of the simulation study | 1 min |
| 7 | `1. thesis scripts/robustness.py` | Robustness checks, needs 1, 2 and 4 | 1 min |
| 8 | `1. thesis scripts/checks.py` | Numbers quoted only in the text, needs 1, 2, 4 and 5 | seconds |

\* measured on a computer with 4 processor cores

## How to run

Python 3.14 was used. In the folder of this repository:

```
pip install -r requirements.txt
python "1. thesis scripts/storm_analysis.py"
```

The other scripts are started in the same way. They find their folders themselves. All results are
already saved in the repository, so any script can be run alone. The random numbers have fixed
seeds, so a repeated run gives the same results.

`simulation.py` computes only the settings missing in its saved files. Two options help to check it:

```
python "3. simulation/simulation.py" --verify     recomputes some settings and compares them with the saved files
python "3. simulation/simulation.py" --quick      small test run, saved separately in "quick_test"
```

## Thesis tables

| Table | Content | Script | File with the numbers |
|---|---|---|---|
| 1, 2 | Properties and definitions of the measures | theory | – |
| 3 | Storms: levels that give the same capital | `storm_analysis.py`, Part 5 | `storms/matched_parameters.csv` |
| 4 | Storms: interval widths | `storm_analysis.py`, Part 4 | `storms/capital_sweep.csv` |
| 5 | Simulation: true widths, *n* = 5000 | `simulation.py`, Parts B and F | `sim_grid.csv`, `sim_student.csv` |
| 6 | Coverage of the VaR interval, Hall-Sheather | `simulation.py`, Part D | `sim_var_bandwidth.csv` |
| 7 | Theorem 4.1 against the simulation | `var_coverage_limit.py` | `var_coverage_limit.csv` |
| 8 | S&P 500: interval widths | `financial_analysis.py`, Part 4 | `sp500/fin_sweep.csv` |
| 9 | Regulatory pair VaR 0.99 and ES 0.975 | `basel_pair_sim.py`; S&P 500 rows: `financial_analysis.py`, Part 5 | `basel/basel_pair_sim.csv`, `sp500/fin_basel.tex` |
| 10 | Summary of the main results | `checks.py`, block B | `checks/checks_output.txt` |
| 11 | Replication of Debrauwer et al. (2025) | `storm_analysis.py`, Part 1 | `storms/storm_output.txt` |
| 12, 13 | Storms: assumptions and decades | `storm_analysis.py`, Part 2 | `storms/storm_output.txt` |
| 14 | Definitions of the empirical quantile | `robustness.py`, Check 3 | `robustness/rob_quantile_def_storms.tex` |
| 15 | Tail index (Hill) | `robustness.py`, Check 2 | `robustness/rob_hill.tex` |
| 16 | Design of the simulation | `simulation.py`, SETTINGS | – |
| 17 | Coverage of the asymptotic intervals | `simulation.py`, Part E | `sim_table_bias_sd_rmse.csv` |
| 18 | Replication of Danielsson & Zhou (2016) | `simulation.py`, Part A | `sim_dz_table1.csv` |
| 19 | S&P 500: description of the losses | `financial_analysis.py`, Part 1 | `sp500/fin_data_summary.tex` |
| 20 | GARCH parameters | `financial_analysis.py`, Part 2 | `sp500/fin_garch_params.tex` |
| 21, 22 | Ljung-Box and ARCH-LM tests | `financial_analysis.py`, Part 3 | `sp500/fin_ljungbox.tex`, `fin_archlm.tex` |
| 23 | S&P 500: levels that give the same capital | `financial_analysis.py`, Part 4 | `sp500/fin_sweep.csv` |
| 24 | S&P 500: bootstrap widths | `financial_analysis.py`, Part 4 | `sp500/fin_sweep_check.tex` |
| 25 | Short samples, 250 and 1000 days | `financial_analysis.py`, Part 6 | `sp500/fin_subsamples.csv` |
| 26, 27 | GJR-GARCH model | `robustness.py`, Check 4 | `robustness/rob_gjr_params.tex`, `rob_gjr_widths.tex` |

Files that begin with `sim_` or `var_` are in `3. simulation/`, the others in `2. results/`.

## Thesis figures

| Figure | File in `graphs_lt/` | Script |
|---|---|---|
| 1 | `var_theorem_example_lt` | `var_coverage_limit.py` |
| 2 | `sweep_bootstrap_lt` | `storm_analysis.py` |
| 3 | `fin_overview_lt` | `financial_analysis.py` |
| 4 | `fin_sweep_bootstrap_lt` | `financial_analysis.py` |
| 5 | `sim_winner_map_lt` | `simulation_figures.py` |
| 6 | `sim_winner_map_student_lt` | `simulation_figures.py` |

The other figures are additional: they show the same results in other ways and are not in the thesis.

## Data

| File in `0. data/` | Source |
|---|---|
| `events-US-1980-2024-Q4.csv` | NOAA National Centers for Environmental Information, *U.S. Billion-Dollar Weather and Climate Disasters* |
| `sp500_daily_2000_2026Q3.csv` | Yahoo Finance, index ^GSPC, 2000-01-03 to 2026-09-30 (downloaded on 2026-10-14) |
| `sp500_daily_2000_2024.csv` | The same series to the end of 2024, used only for a comparison in Appendix 3 |

## Names used in the code and in the thesis

| Code | Thesis |
|---|---|
| VaR, `p` | VaR, lygmuo *p* |
| ES, `tau` | ES, lygmuo τ |
| Extremile, `tau'` | Ekstremilis, lygmuo τ′ |
| Expectile, `delta` | Ekspektilis, lygmuo δ |
| capital `C`, equal capital, matched level | kapitalas *C*, vienodas kapitalas, suderintas lygmuo |
| relative width | santykinis plotis |
| asymptotic interval, coverage | asimptotinis pasikliautinasis intervalas, padengimas |
| bootstrap | saviranka |
| tail index | uodegos indeksas |
| meanimile class | minimilių klasė |

## Main sources

- Debrauwer, Gijbels & Herrmann (2025). *On a general class of functionals: Statistical inference and
  application to risk measures.* Electronic Journal of Statistics 19. Called "the paper" in the code.
- Danielsson & Zhou (2016). *Why risk is so hard to measure.*
- Hall & Sheather (1988). *On the distribution of a Studentized quantile.*

The full list of references is in the thesis. As stated there, the AI tool Claude (Anthropic) was
used as an aid for writing, optimising and checking the code.
