from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf


def latest_possible_end_date(today: date | None = None) -> str:
    """Return an exclusive end date intended to include the latest completed US session."""
    today = today or date.today()
    return (today + timedelta(days=1)).isoformat()


def download_adjusted_prices(
    tickers: list[str],
    start: str,
    end: str | None = None,
    cache_path: str | Path = "data/adjusted_prices.csv",
    use_cache: bool = True,
) -> pd.DataFrame:
    cache_path = Path(cache_path)
    if use_cache and cache_path.exists():
        prices = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if set(tickers).issubset(prices.columns):
            return prices[tickers].dropna(how="all")

    data = yf.download(
        tickers,
        start=start,
        end=end or latest_possible_end_date(),
        auto_adjust=False,
        progress=False,
        actions=False,
        group_by="column",
        threads=True,
    )
    if data.empty:
        raise RuntimeError("No market data returned from yfinance.")

    if isinstance(data.columns, pd.MultiIndex):
        if "Adj Close" in data.columns.get_level_values(0):
            prices = data["Adj Close"].copy()
        else:
            prices = data["Close"].copy()
    else:
        prices = data.to_frame(name=tickers[0]) if isinstance(data, pd.Series) else data[["Adj Close"]]
        prices.columns = tickers

    prices = prices.sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices[tickers].dropna(how="all")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache_path)
    return prices


def clean_price_data(prices: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    prices = prices.copy().sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]
    prices = prices.dropna(how="all")

    missing_ratio = prices.isna().mean()
    if (missing_ratio > 0.02).any():
        missing = missing_ratio[missing_ratio > 0.02].round(3).to_dict()
        raise ValueError(f"Unexpectedly high missing price ratio: {missing}")

    prices = prices.ffill(limit=2).dropna()
    if benchmark not in prices.columns:
        raise ValueError(f"Benchmark {benchmark} missing from price data.")
    return prices


def returns_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change(fill_method=None).dropna(how="any")


def data_quality_summary(prices: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    rows = [
        ("first_price_date", prices.index.min().date().isoformat()),
        ("last_price_date", prices.index.max().date().isoformat()),
        ("price_observations", len(prices)),
        ("return_observations", len(returns)),
        ("max_missing_ratio_after_cleaning", float(prices.isna().mean().max())),
    ]
    return pd.DataFrame(rows, columns=["check", "value"])
