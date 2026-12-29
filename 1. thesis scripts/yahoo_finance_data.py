"""
DOWNLOAD OF THE S&P 500 DATA (thesis, Section 7.1)
==================================================
Downloads the daily closing prices of the S&P 500 index from Yahoo Finance and saves
them as 0. data/sp500_daily_2000_2026Q3.csv. The date of the download is written to
0. data/sp500_download_info.txt.

The data used in the thesis are already in the folder "0. data", so this script does
NOT have to be run. It shows where the data come from. Yahoo Finance may revise its
data, so a new download can differ slightly from the saved file, which it replaces.
"""

from datetime import date

import pandas as pd
import yfinance as yf

from output_tools import DATA, SP500_CSV

TICKER = "^GSPC"                             # S&P 500 index on Yahoo Finance
START, END = "2000-01-01", "2026-10-01"      # END is not included: last day 30 Sep 2026


def main():
    """Downloads the prices, saves them and prints simple checks of the data."""
    raw = yf.download(TICKER, start=START, end=END, interval="1d", auto_adjust=False,
                      progress=False)
    if raw.empty:
        raise SystemExit("No data were downloaded. Check the internet connection.")
    if isinstance(raw.columns, pd.MultiIndex):       # new yfinance versions: two header rows
        raw.columns = raw.columns.get_level_values(0)

    prices = raw[["Close"]].rename(columns={"Close": "close"}).dropna()
    prices.index.name = "date"
    prices.to_csv(SP500_CSV)
    (DATA / "sp500_download_info.txt").write_text(
        f"Source: Yahoo Finance via yfinance, ticker {TICKER}\n"
        f"Period requested: {START} to {END} (end exclusive)\n"
        f"Downloaded on: {date.today().isoformat()}\n"
        f"Rows: {len(prices)}\n")

    # simple checks: number of days, first and last day, longest gap between two days
    # (up to 5 days are weekends and holidays; 7 days after 11 September 2001)
    gap = prices.index.to_series().diff().dt.days.max()
    print(f"saved {SP500_CSV.name}: {len(prices)} days, {prices.index[0].date()} to "
          f"{prices.index[-1].date()}, longest gap {gap:.0f} days, prices "
          f"{prices.close.min():.2f} to {prices.close.max():.2f}")


if __name__ == "__main__":
    main()
