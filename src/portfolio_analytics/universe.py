from __future__ import annotations

# Roughly the S&P 100 as of late 2026, with current GICS sectors. These are today's members,
# so testing them historically carries survivorship bias: companies that shrank, merged or
# failed between 2005 and 2026 are missing. BACKTEST.md discusses how this affects results.
UNIVERSE: dict[str, str] = {
    "AAPL": "Information Technology",
    "ACN": "Information Technology",
    "ADBE": "Information Technology",
    "AMD": "Information Technology",
    "AVGO": "Information Technology",
    "CRM": "Information Technology",
    "CSCO": "Information Technology",
    "IBM": "Information Technology",
    "INTC": "Information Technology",
    "INTU": "Information Technology",
    "MSFT": "Information Technology",
    "NOW": "Information Technology",
    "NVDA": "Information Technology",
    "ORCL": "Information Technology",
    "PLTR": "Information Technology",
    "QCOM": "Information Technology",
    "TXN": "Information Technology",
    "CHTR": "Communication Services",
    "CMCSA": "Communication Services",
    "DIS": "Communication Services",
    "GOOGL": "Communication Services",
    "META": "Communication Services",
    "NFLX": "Communication Services",
    "T": "Communication Services",
    "TMUS": "Communication Services",
    "VZ": "Communication Services",
    "AMZN": "Consumer Discretionary",
    "BKNG": "Consumer Discretionary",
    "F": "Consumer Discretionary",
    "GM": "Consumer Discretionary",
    "HD": "Consumer Discretionary",
    "LOW": "Consumer Discretionary",
    "MCD": "Consumer Discretionary",
    "NKE": "Consumer Discretionary",
    "SBUX": "Consumer Discretionary",
    "TSLA": "Consumer Discretionary",
    "CL": "Consumer Staples",
    "COST": "Consumer Staples",
    "KO": "Consumer Staples",
    "MDLZ": "Consumer Staples",
    "MO": "Consumer Staples",
    "PEP": "Consumer Staples",
    "PG": "Consumer Staples",
    "PM": "Consumer Staples",
    "TGT": "Consumer Staples",
    "WMT": "Consumer Staples",
    "AIG": "Financials",
    "AXP": "Financials",
    "BAC": "Financials",
    "BLK": "Financials",
    "BNY": "Financials",
    "BRK-B": "Financials",
    "C": "Financials",
    "COF": "Financials",
    "GS": "Financials",
    "JPM": "Financials",
    "MA": "Financials",
    "MET": "Financials",
    "MS": "Financials",
    "PYPL": "Financials",
    "SCHW": "Financials",
    "USB": "Financials",
    "V": "Financials",
    "WFC": "Financials",
    "ABBV": "Health Care",
    "ABT": "Health Care",
    "AMGN": "Health Care",
    "BMY": "Health Care",
    "CVS": "Health Care",
    "DHR": "Health Care",
    "GILD": "Health Care",
    "ISRG": "Health Care",
    "JNJ": "Health Care",
    "LLY": "Health Care",
    "MDT": "Health Care",
    "MRK": "Health Care",
    "PFE": "Health Care",
    "TMO": "Health Care",
    "UNH": "Health Care",
    "BA": "Industrials",
    "CAT": "Industrials",
    "DE": "Industrials",
    "EMR": "Industrials",
    "FDX": "Industrials",
    "GD": "Industrials",
    "GE": "Industrials",
    "HON": "Industrials",
    "LMT": "Industrials",
    "MMM": "Industrials",
    "RTX": "Industrials",
    "UBER": "Industrials",
    "UNP": "Industrials",
    "UPS": "Industrials",
    "COP": "Energy",
    "CVX": "Energy",
    "XOM": "Energy",
    "DUK": "Utilities",
    "NEE": "Utilities",
    "SO": "Utilities",
    "AMT": "Real Estate",
    "SPG": "Real Estate",
    "LIN": "Materials",
}

# Vendor adjustment errors found by the large-move screen in the data quality report.
# History before the listed date is discarded rather than patched with estimated prices,
# so the stock re-enters the eligible universe once it has a clean 12-month record.
KNOWN_DATA_ISSUES: dict[str, tuple[str, str]] = {
    "DHR": ("2016-07-05", "the 2016 Fortive spin-off was booked as both a 1.319 split and a $24.56 dividend, inflating earlier adjusted prices"),
}

# Daily moves above the quality screen's threshold that were checked by hand against news
# and kept. The report marks any flagged move missing from this list as unreviewed.
REVIEWED_MOVES: dict[tuple[str, str], str] = {
    ("AIG", "2009-03-16"): "Government-supported insurer during the March 2009 market rebound",
    ("AMD", "2016-04-22"): "First-quarter results and a licensing joint venture announced the same day",
    ("C", "2008-11-24"): "US government support package announced on 23 November 2008",
    ("MS", "2008-10-13"): "Mitsubishi UFJ investment completed during the bank-rescue rally",
    ("RTX", "2020-04-06"): "Market-wide rally three days after the Carrier and Otis spin-off (SPY +6.7%, Boeing +19.5%); the spin-off was adjusted on 3 April",
}

# Spin-offs inside the universe, used to check that the vendor's price adjustment is
# consistent. Each entry is (parent ticker, first regular-way trading date, spun-off company).
SPINOFF_CHECKS: tuple[tuple[str, str, str], ...] = (
    ("ABT", "2013-01-02", "AbbVie"),
    ("COP", "2012-05-01", "Phillips 66"),
    ("DHR", "2023-10-02", "Veralto"),
    ("GE", "2023-01-04", "GE HealthCare"),
    ("GE", "2024-04-02", "GE Vernova"),
    ("HON", "2018-10-01", "Garrett Motion"),
    ("HON", "2018-10-29", "Resideo"),
    ("IBM", "2021-11-04", "Kyndryl"),
    ("MDLZ", "2012-10-02", "Kraft Foods Group"),
    ("MET", "2017-08-07", "Brighthouse Financial"),
    ("MMM", "2024-04-01", "Solventum"),
    ("MO", "2007-04-02", "Kraft Foods"),
    ("MO", "2008-03-31", "Philip Morris International"),
    ("MRK", "2021-06-03", "Organon"),
    ("PFE", "2020-11-17", "Viatris"),
    ("RTX", "2020-04-03", "Carrier and Otis"),
    ("T", "2022-04-11", "Warner Bros. Discovery"),
)

BENCHMARK = "SPY"
RISK_FREE_PROXY = "^IRX"

# Prices start one month before the first year of signals so that a full 12-month
# lookback exists at the first rebalance. The end date is a fixed completed month.
PRICE_START = "2003-12-01"
PRICE_END = "2026-11-30"


def tickers() -> list[str]:
    return sorted(UNIVERSE)
