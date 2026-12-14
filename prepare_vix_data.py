"""
prepare_vix_data.py
===================
Downloads CBOE VIX term structure data from Yahoo Finance and produces
a clean, dated CSV for use with the VolatilityRegimeClassifier.

Tickers used:
    ^VIX9D  — 9-day expected volatility
    ^VIX    — 30-day spot VIX (the standard VIX)
    ^VIX3M  — 3-month VIX (93-day)
    ^VIX6M  — 6-month VIX (184-day)

Output: vix_term_structure.csv
Columns: date, vix9d, vix, vix3m, vix6m

Usage:
    pip install yfinance pandas
    python prepare_vix_data.py

Bias-safety notes:
    - Uses daily CLOSE values from Yahoo Finance (end-of-day, not forward-filled).
    - Rows with ANY missing VIX component are kept as NaN — never filled forward.
    - The output CSV includes a 'null_flag' column to mark incomplete sessions.
"""

import sys
import warnings
from datetime import date

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    sys.exit(
        "yfinance is required. Install with:  pip install yfinance"
    )

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TICKERS = {
    "vix9d": "^VIX9D",
    "vix":   "^VIX",
    "vix3m": "^VIX3M",
    "vix6m": "^VIX6M",
}

START_DATE = "2014-01-01"   # ^VIX9D available from ~2014
END_DATE   = date.today().isoformat()
OUTPUT_CSV = "vix_term_structure.csv"


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_vix_series(start: str, end: str) -> pd.DataFrame:
    """
    Download all four CBOE VIX series and merge on date.
    Returns a DataFrame with columns: vix9d, vix, vix3m, vix6m.
    """
    frames = {}
    print(f"Downloading VIX term structure data: {start} → {end}\n")

    for col_name, ticker in TICKERS.items():
        print(f"  Fetching {ticker} ...")
        try:
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=False,
                progress=False,
            )
            if raw.empty:
                warnings.warn(f"No data returned for {ticker}. It may not be available on free tier.")
                frames[col_name] = pd.Series(dtype=float, name=col_name)
            else:
                # Use Close price — end-of-day settlement
                close = raw["Close"].squeeze()
                close.name = col_name
                frames[col_name] = close
        except Exception as e:
            warnings.warn(f"Failed to download {ticker}: {e}")
            frames[col_name] = pd.Series(dtype=float, name=col_name)

    df = pd.DataFrame(frames)
    df.index.name = "date"
    df.index = pd.to_datetime(df.index).normalize()
    return df


# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------

def run_quality_checks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate the downloaded data and add diagnostic columns.
    Does NOT forward-fill or back-fill any values.
    """
    print("\n--- Data Quality Report ---")
    total = len(df)
    print(f"Total sessions: {total}")
    print(f"Date range:     {df.index.min().date()} → {df.index.max().date()}")
    print()

    for col in ["vix9d", "vix", "vix3m", "vix6m"]:
        if col not in df.columns:
            print(f"  {col:<8}  MISSING COLUMN")
            continue
        n_null  = df[col].isna().sum()
        n_valid = total - n_null
        null_pct = n_null / total * 100 if total > 0 else 0
        lo, hi   = df[col].min(), df[col].max()
        mean_val = df[col].mean()
        print(
            f"  {col:<8}  valid={n_valid:>5}  nulls={n_null:>4} ({null_pct:.1f}%)  "
            f"range=[{lo:.2f}, {hi:.2f}]  mean={mean_val:.2f}"
        )

    # Mark rows where any component is missing
    df["null_flag"] = df[["vix9d", "vix", "vix3m", "vix6m"]].isna().any(axis=1).astype(int)
    complete = (~df["null_flag"].astype(bool)).sum()
    print(f"\nComplete rows (all 4 VIX values present): {complete}/{total} ({complete/total:.1%})")

    # Sanity check: VIX should not be zero
    if (df["vix"] == 0).any():
        warnings.warn("VIX column contains zero values — check data source.")

    # Sanity check: term structure ordering in typical contango
    # In normal markets: VIX9D < VIX < VIX3M < VIX6M
    # We just report the % of days where the typical ordering holds
    valid = df.dropna(subset=["vix9d", "vix", "vix3m", "vix6m"])
    normal_order = (
        (valid["vix9d"] < valid["vix"]) &
        (valid["vix"]   < valid["vix3m"]) &
        (valid["vix3m"] < valid["vix6m"])
    )
    pct_contango = normal_order.mean() * 100
    print(f"Sessions in full contango (VIX9D<VIX<VIX3M<VIX6M): {pct_contango:.1f}%")

    # Term structure slope
    df["ts_slope"] = (df["vix6m"] - df["vix9d"]) / df["vix"].replace(0, np.nan)
    print(f"Avg term structure slope (VIX6M-VIX9D)/VIX:         {df['ts_slope'].mean():.4f}")

    return df


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path)
    print(f"\nSaved: {path}  ({len(df)} rows, {len(df.columns)} columns)")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def run(start: str = START_DATE, end: str = END_DATE, output: str = OUTPUT_CSV) -> pd.DataFrame:
    df = download_vix_series(start, end)
    df = run_quality_checks(df)
    save_csv(df, output)
    return df


if __name__ == "__main__":
    df = run()
    print("\nFirst 5 rows:")
    print(df.head().to_string())
    print("\nLast 5 rows:")
    print(df.tail().to_string())
    print("\nDone.")
