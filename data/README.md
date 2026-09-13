# Data

This project uses public market data downloaded through `yfinance`.

Raw and cached price files are intentionally excluded from Git to keep the repository lightweight and reproducible. Run the analysis pipeline to recreate the local cache and outputs.

Adjusted close prices are used so splits and distributions are reflected in the return series.

The pipeline validates requested tickers, date ordering, required columns and benchmark availability before calculating returns. Missing observations are forward-filled for at most two trading days, then any remaining incomplete rows are dropped so the portfolio and benchmark share a common trading-date index.

Generated data-quality checks are saved to `outputs/data_quality_summary.csv`.
