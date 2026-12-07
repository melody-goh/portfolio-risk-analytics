from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

FRENCH_LIBRARY = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_DATASETS = ("F-F_Research_Data_Factors", "F-F_Momentum_Factor")


def validate_market_inputs(tickers: list[str], start: str, end: str | None = None) -> list[str]:
    if not tickers:
        raise ValueError("At least one ticker is required.")

    cleaned = [ticker.strip().upper() for ticker in tickers]
    if any(not ticker for ticker in cleaned):
        raise ValueError("Ticker symbols cannot be blank.")
    if len(set(cleaned)) != len(cleaned):
        duplicates = sorted({ticker for ticker in cleaned if cleaned.count(ticker) > 1})
        raise ValueError(f"Duplicate tickers supplied: {duplicates}")

    start_date = pd.Timestamp(start)
    end_date = pd.Timestamp(end) if end is not None else None
    if end_date is not None and start_date >= end_date:
        raise ValueError("Start date must be before end date.")

    return cleaned


def latest_possible_end_date(today: date | None = None) -> str:
    """Return a yfinance-style exclusive end date; this does not validate market close."""
    today = today or date.today()
    return (today + timedelta(days=1)).isoformat()


def cache_covers(cached: pd.DataFrame, tickers: list[str], start: str, end: str | None, tolerance_days: int = 7) -> bool:
    """Whether a cached panel holds every ticker over the requested window.

    end is exclusive, as in yfinance. The tolerance allows for weekends and market holidays
    at either edge; an open-ended request only checks the start.
    """
    if cached.empty or not set(tickers).issubset(cached.columns):
        return False
    tolerance = pd.Timedelta(days=tolerance_days)
    if cached.index.min() > pd.Timestamp(start) + tolerance:
        return False
    return end is None or cached.index.max() >= pd.Timestamp(end) - pd.Timedelta(days=1) - tolerance


def download_adjusted_prices(
    tickers: list[str],
    start: str,
    end: str | None = None,
    cache_path: str | Path = "data/adjusted_prices.csv",
    use_cache: bool = True,
) -> pd.DataFrame:
    tickers = validate_market_inputs(tickers, start, end)
    cache_path = Path(cache_path)
    if use_cache and cache_path.exists():
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if cache_covers(cached, tickers, start, end):
            window = cached.loc[start:] if end is None else cached.loc[start : pd.Timestamp(end) - pd.Timedelta(days=1)]
            return window[tickers].dropna(how="all")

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


def clean_price_data(
    prices: pd.DataFrame,
    benchmark: str,
    expected_tickers: list[str] | None = None,
    max_missing_ratio: float = 0.02,
    fill_limit: int = 2,
) -> pd.DataFrame:
    if prices.empty:
        raise ValueError("Price data is empty.")

    prices = prices.copy().sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]
    prices = prices.dropna(how="all")

    if benchmark not in prices.columns:
        raise ValueError(f"Benchmark {benchmark} missing from price data.")
    if expected_tickers is not None:
        missing_columns = sorted(set(expected_tickers) - set(prices.columns))
        if missing_columns:
            raise ValueError(f"Price data missing expected columns: {missing_columns}")
        prices = prices[expected_tickers]

    missing_ratio = prices.isna().mean()
    if (missing_ratio > max_missing_ratio).any():
        missing = missing_ratio[missing_ratio > max_missing_ratio].round(3).to_dict()
        raise ValueError(f"Unexpectedly high missing price ratio: {missing}")

    prices = prices.ffill(limit=fill_limit).dropna()
    if prices.empty:
        raise ValueError("No complete aligned price observations remain after cleaning.")
    return prices


def returns_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change(fill_method=None).dropna(how="any")


def data_quality_summary(
    raw_prices: pd.DataFrame,
    cleaned_prices: pd.DataFrame,
    returns: pd.DataFrame,
    expected_tickers: list[str],
    benchmark: str,
    fill_limit: int = 2,
) -> pd.DataFrame:
    raw = raw_prices.copy().sort_index()
    raw = raw[~raw.index.duplicated(keep="last")]
    raw = raw.dropna(how="all")
    raw = raw.reindex(columns=expected_tickers)
    filled = raw.ffill(limit=fill_limit)

    missing_before = raw.isna()
    filled_values = int((missing_before & filled.notna()).sum().sum())
    dropped_rows = int(len(filled) - len(filled.dropna()))
    aligned = cleaned_prices.index[1:].equals(returns.index)
    returns_reconstruct_prices = len(cleaned_prices) == len(returns) + 1

    rows = [
        ("expected_columns_present", set(expected_tickers).issubset(raw_prices.columns), "All requested securities and benchmark are present."),
        ("benchmark_present", benchmark in cleaned_prices.columns, "Benchmark is available after cleaning."),
        ("first_price_date", cleaned_prices.index.min().date().isoformat(), "First aligned adjusted-price observation."),
        ("last_price_date", cleaned_prices.index.max().date().isoformat(), "Last aligned adjusted-price observation."),
        ("price_observations", len(cleaned_prices), "Aligned price rows after cleaning."),
        ("return_observations", len(returns), "Daily return rows after price-to-return conversion."),
        ("raw_missing_values", int(missing_before.sum().sum()), "Missing values before forward-fill and row dropping."),
        ("max_raw_missing_ratio", float(raw.isna().mean().max()), "Highest raw missing ratio across requested columns."),
        ("values_forward_filled", filled_values, f"Values filled using forward-fill with limit={fill_limit}."),
        ("rows_dropped_after_fill", dropped_rows, "Rows still incomplete after limited forward-fill."),
        ("max_missing_ratio_after_cleaning", float(cleaned_prices.isna().mean().max()), "Should be 0 after common-date alignment."),
        ("price_return_row_reconciliation", returns_reconstruct_prices, "Return rows should equal cleaned price rows minus one."),
        ("returns_dates_unique", returns.index.is_unique, "Return index has no duplicate trading dates."),
        ("cleaned_price_dates_unique", cleaned_prices.index.is_unique, "Cleaned price index has no duplicate trading dates."),
        ("returns_aligned_to_cleaned_prices", aligned, "Returns share cleaned price dates except the first price-only date."),
    ]
    return pd.DataFrame(rows, columns=["check", "value", "note"])


def clean_panel_prices(
    prices: pd.DataFrame,
    required: list[str],
    history_cutoffs: dict[str, str] | None = None,
    fill_limit: int = 5,
) -> pd.DataFrame:
    """Clean a price panel whose members started trading on different dates.

    Unlike clean_price_data, rows are never dropped. Missing values before a stock's first
    price mean it was not yet listed. Interior gaps are forward-filled up to fill_limit days;
    longer gaps stay missing so a backtest holding that stock fails instead of assuming a
    flat price.
    """
    if prices.empty:
        raise ValueError("Price data is empty.")

    prices = prices.copy().sort_index()
    prices = prices[~prices.index.duplicated(keep="last")].dropna(how="all")

    empty = sorted(prices.columns[prices.isna().all()])
    if empty:
        raise ValueError(f"No price data returned for: {empty}")
    missing_required = sorted(set(required) - set(prices.columns))
    if missing_required:
        raise ValueError(f"Required series missing from price data: {missing_required}")

    for ticker, first_date in (history_cutoffs or {}).items():
        if ticker in prices.columns:
            prices.loc[prices.index < pd.Timestamp(first_date), ticker] = np.nan

    cleaned = prices.ffill(limit=fill_limit)
    incomplete = [ticker for ticker in required if cleaned[ticker].isna().any()]
    if incomplete:
        raise ValueError(f"Required series still incomplete after cleaning: {incomplete}")
    return cleaned


def panel_quality_report(
    raw_prices: pd.DataFrame,
    cleaned_prices: pd.DataFrame,
    move_threshold: float = 0.5,
) -> pd.DataFrame:
    """Per-ticker coverage and a screen for daily moves large enough to warrant a manual check."""
    rows = []
    returns = cleaned_prices.pct_change(fill_method=None)
    for ticker in cleaned_prices.columns:
        raw = raw_prices[ticker]
        clean = cleaned_prices[ticker]
        first, last = raw.first_valid_index(), raw.last_valid_index()
        raw_interior = raw.loc[first:last]
        clean_interior = clean.loc[clean.first_valid_index():clean.last_valid_index()]
        moves = returns[ticker].dropna()
        largest = moves.abs().idxmax()
        rows.append(
            {
                "ticker": ticker,
                "first_raw_price": first.date().isoformat(),
                "first_usable_price": clean.first_valid_index().date().isoformat(),
                "last_price": last.date().isoformat(),
                "interior_missing_raw": int(raw_interior.isna().sum()),
                "interior_missing_after_fill": int(clean_interior.isna().sum()),
                "largest_daily_move": float(moves.loc[largest]),
                "largest_move_date": largest.date().isoformat(),
                "flagged_for_review": bool(abs(moves.loc[largest]) > move_threshold),
            }
        )
    return pd.DataFrame(rows)


def parse_french_monthly(text: str) -> pd.DataFrame:
    """Monthly rows from a Ken French data library CSV, as decimals indexed by month end.

    The files carry a text preamble, a monthly table keyed YYYYMM and then an annual
    table keyed YYYY; only the monthly table is kept. -99.99 marks missing values.
    """
    columns: list[str] | None = None
    rows: dict[pd.Timestamp, list[float]] = {}
    for line in text.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if columns is None and len(fields) > 1 and fields[0] == "":
            columns = fields[1:]
        elif columns is not None and re.fullmatch(r"\d{6}", fields[0]):
            month_end = pd.Timestamp(f"{fields[0][:4]}-{fields[0][4:]}-01") + pd.offsets.MonthEnd(0)
            rows[month_end] = [float(value) for value in fields[1:]]
    if columns is None or not rows:
        raise ValueError("No monthly table found in factor file.")
    table = pd.DataFrame.from_dict(rows, orient="index", columns=columns)
    return table.replace(-99.99, np.nan) / 100


def download_french_factors(cache_path: str | Path, use_cache: bool = True) -> pd.DataFrame:
    """Monthly Fama-French market, size and value factors with the momentum factor and T-bill rate."""
    cache_path = Path(cache_path)
    if use_cache and cache_path.exists():
        return pd.read_csv(cache_path, index_col=0, parse_dates=True)

    tables = []
    for dataset in FRENCH_DATASETS:
        with urllib.request.urlopen(f"{FRENCH_LIBRARY}{dataset}_CSV.zip", timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        text = archive.read(archive.namelist()[0]).decode("latin-1")
        tables.append(parse_french_monthly(text))

    factors = pd.concat(tables, axis=1, join="inner").rename(columns={"Mkt-RF": "MKT", "Mom": "UMD"})
    factors = factors[["MKT", "SMB", "HML", "UMD", "RF"]].dropna()
    factors.index.name = "month"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    factors.to_csv(cache_path)
    return factors


def spinoff_adjustment_check(
    prices: pd.DataFrame,
    events: tuple[tuple[str, str, str], ...] | list[tuple[str, str, str]],
    window_days: int = 3,
    threshold: float = 0.15,
) -> pd.DataFrame:
    """Largest daily move around each spin-off date.

    A parent's price drops by roughly the value distributed when its spin-off starts trading.
    If the vendor's adjustment is missing or applied twice, a jump of that size appears in the
    adjusted series; a correct adjustment leaves only ordinary market noise.
    """
    returns = prices.pct_change(fill_method=None)
    rows = []
    for ticker, event_date, entity in events:
        if ticker not in returns.columns:
            continue
        position = returns.index.searchsorted(pd.Timestamp(event_date))
        window = returns[ticker].iloc[max(position - window_days, 0) : position + window_days + 1].dropna()
        if window.empty:
            continue
        largest = window.abs().idxmax()
        rows.append(
            {
                "ticker": ticker,
                "event_date": event_date,
                "spun_off": entity,
                "largest_move": float(window.loc[largest]),
                "largest_move_date": largest.date().isoformat(),
                "suspicious": bool(abs(window.loc[largest]) > threshold),
            }
        )
    return pd.DataFrame(rows)
