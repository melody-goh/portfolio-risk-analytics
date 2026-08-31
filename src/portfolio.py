from __future__ import annotations

import pandas as pd


HOLDINGS = {
    "AAPL": {"name": "Apple", "sector": "Information Technology", "exposure": "Mega-cap growth / consumer hardware", "cluster": "Mega-cap growth"},
    "MSFT": {"name": "Microsoft", "sector": "Information Technology", "exposure": "Mega-cap growth / enterprise software", "cluster": "Mega-cap growth"},
    "AMZN": {"name": "Amazon", "sector": "Consumer Discretionary", "exposure": "E-commerce / cloud / growth", "cluster": "Mega-cap growth"},
    "GOOGL": {"name": "Alphabet", "sector": "Communication Services", "exposure": "Digital advertising / cloud / growth", "cluster": "Mega-cap growth"},
    "JPM": {"name": "JPMorgan Chase", "sector": "Financials", "exposure": "Banks / credit / rates", "cluster": "Financial cyclicals"},
    "XOM": {"name": "Exxon Mobil", "sector": "Energy", "exposure": "Oil and gas / commodity cycle", "cluster": "Real economy cyclicals"},
    "JNJ": {"name": "Johnson & Johnson", "sector": "Health Care", "exposure": "Defensive health care", "cluster": "Defensive"},
    "PG": {"name": "Procter & Gamble", "sector": "Consumer Staples", "exposure": "Defensive consumer staples", "cluster": "Defensive"},
    "CAT": {"name": "Caterpillar", "sector": "Industrials", "exposure": "Cyclicals / machinery / infrastructure", "cluster": "Real economy cyclicals"},
    "NEE": {"name": "NextEra Energy", "sector": "Utilities", "exposure": "Utilities / renewables / rates", "cluster": "Rate-sensitive defensive"},
}

BENCHMARK = "SPY"
START_DATE = "2021-01-01"
ANALYSIS_END_DATE = "2026-08-27"
TRADING_DAYS = 252
RISK_FREE_RATE = 0.02


def portfolio_table() -> pd.DataFrame:
    tickers = list(HOLDINGS)
    weight = 1 / len(tickers)
    rows = []
    for ticker, details in HOLDINGS.items():
        rows.append({"ticker": ticker, "weight": weight, **details})
    return pd.DataFrame(rows)


def equal_weights() -> pd.Series:
    tickers = list(HOLDINGS)
    return pd.Series(1 / len(tickers), index=tickers, name="weight")


def hhi(weights: pd.Series) -> float:
    return float((weights.astype(float) ** 2).sum())
