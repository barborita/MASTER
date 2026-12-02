"""
DOWNLOAD THE FINANCIAL DATA - S&P 500 daily closing prices, 2000 to 30 Sept 2026
=====================================================================
Run once. Saves sp500_daily_2000_2026Q3.csv in the same folder as this script,
plus a small text file recording when and from where the data were downloaded
(state this in the thesis, since Yahoo data can be revised).

Requirements:  pip install yfinance pandas
If yfinance fails, see FALLBACK at the bottom of this file.
"""

from datetime import date
from pathlib import Path
import pandas as pd
import yfinance as yf

HERE = Path(__file__).parent.parent / "0. data"     # saved into the data folder
TICKER = "^GSPC"            # S&P 500 index on Yahoo Finance
START, END = "2000-01-01", "2026-10-01"   # END is exclusive: last day = 30 Sept 2026
OUT = HERE / "sp500_daily_2000_2026Q3.csv"

raw = yf.download(TICKER, start=START, end=END, interval="1d",
                  auto_adjust=False, progress=False)
if raw.empty:
    raise SystemExit("No data downloaded - check the internet connection or use the FALLBACK.")

# recent yfinance versions return two-level column names; keep the first level
if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.get_level_values(0)

data = raw[["Close"]].rename(columns={"Close": "close"})
data.index.name = "date"
data = data.dropna()
data.to_csv(OUT)

# --- sanity checks -------------------------------------------------------
gaps = data.index.to_series().diff().dt.days
print(f"saved {OUT}")
print(f"rows:            {len(data)}")
print(f"first / last:    {data.index[0].date()}  /  {data.index[-1].date()}")
print(f"missing values:  {int(data['close'].isna().sum())}")
print(f"largest gap:     {int(gaps.max())} days (weekends/holidays: up to 4-5 is normal;"
      " 7 around 11 Sept 2001)")
print(f"close range:     {data['close'].min():.2f} to {data['close'].max():.2f}")

(HERE / "sp500_download_info.txt").write_text(
    f"Source: Yahoo Finance via yfinance, ticker {TICKER}\n"
    f"Period requested: {START} to {END} (end exclusive)\n"
    f"Downloaded on: {date.today().isoformat()}\n"
    f"Rows: {len(data)}\n")
print("saved sp500_download_info.txt (cite the download date in the thesis)")

# FALLBACK (if Yahoo blocks the download):
# Stooq offers the full S&P 500 history as a CSV without an account:
#   open  https://stooq.com/q/d/l/?s=^spx&i=d  in a browser, save the file,
#   then keep the rows from 2000-01-01 to 2026-09-30 and the 'Close' column.