# Data

This project uses public market data downloaded through `yfinance`.

Raw and cached price files are intentionally excluded from Git to keep the repository lightweight and reproducible. Run the analysis pipeline to recreate the local cache and outputs.

Adjusted close prices are used so splits and distributions are reflected in the return series.

The pipeline validates requested tickers, date ordering, required columns and benchmark availability before calculating returns. Missing observations are forward-filled for at most two trading days, then any remaining incomplete rows are dropped so the portfolio and benchmark share a common trading-date index.

Generated data-quality checks are saved to `outputs/data_quality_summary.csv`.

The momentum backtest caches its own files: `universe_prices.csv` for the stock universe and SPY, `risk_free.csv` for the 13-week T-bill yield (`^IRX`), and `ff_factors_monthly.csv` for the monthly Fama-French and momentum factors from Kenneth French's data library. Its panel allows stocks to start trading at different dates: missing prices before a listing are kept as missing rather than dropped, interior gaps are forward-filled for at most five trading days, and any longer gap makes the backtest stop if the stock is held.
