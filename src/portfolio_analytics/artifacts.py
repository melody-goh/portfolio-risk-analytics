"""Writes a study's tables, figures and run metadata to disk."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_analytics.evaluation import monthly_returns
from portfolio_analytics.study import EQUAL_WEIGHT, MOMENTUM, MarketData, Study
from portfolio_analytics.visualisation import (
    plot_active_return_attribution,
    plot_backtest_drawdowns,
    plot_backtest_growth,
    plot_calendar_active_returns,
    plot_cost_sensitivity,
    plot_robustness_grid,
    plot_rolling_beta,
    plot_sector_tilts,
)


def content_hash(frame: pd.DataFrame | pd.Series) -> str:
    """Hash of the values and index, independent of how the data was stored."""
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()).hexdigest()[:16]


def write_tables(study: Study, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    study.performance.to_csv(output_dir / "performance.csv")
    study.relative.to_csv(output_dir / "relative_performance.csv", index_label="comparison")
    study.inference.to_csv(output_dir / "inference_sensitivity.csv", index=False)
    pd.Series(study.power, name="value").to_csv(output_dir / "power.csv", index_label="measure")
    study.costs.to_csv(output_dir / "cost_sensitivity.csv", index=False)
    study.factors.to_csv(output_dir / "factor_exposures.csv", index=False)
    study.periods.to_csv(output_dir / "subperiods.csv", index=False)
    study.calendar.to_csv(output_dir / "calendar_year_returns.csv")
    study.robustness.to_csv(output_dir / "robustness_grid.csv", index=False)
    study.sector_tilts.to_csv(output_dir / "sector_tilts.csv")
    study.attribution_by_sector.to_csv(output_dir / "sector_attribution.csv")
    study.sector_comparison.to_csv(output_dir / "sector_relative_comparison.csv")
    study.latest_holdings.to_csv(output_dir / "latest_holdings_risk.csv")
    study.momentum.trades.to_csv(output_dir / "momentum_trades.csv", index=False)
    study.quality.to_csv(output_dir / "data_quality.csv", index=False)
    study.spinoffs.to_csv(output_dir / "spinoff_checks.csv", index=False)
    monthly_returns(study.returns).to_csv(output_dir / "monthly_returns.csv", index_label="month")


def write_figures(study: Study, figure_dir: Path) -> None:
    crash = study.crash
    plot_backtest_growth(study.returns, figure_dir / "growth.png")
    plot_backtest_drawdowns(study.returns, figure_dir / "drawdowns.png")
    plot_calendar_active_returns(study.calendar[MOMENTUM] - study.calendar[EQUAL_WEIGHT], figure_dir / "calendar_active_returns.png")
    plot_cost_sensitivity(study.costs, study.breakeven_bps, study.config.cost_bps, figure_dir / "cost_sensitivity.png")
    plot_rolling_beta(study.betas, figure_dir / "rolling_beta.png", shade=(crash.start_month, crash.end_month))
    plot_robustness_grid(study.robustness, figure_dir / "robustness_grid.png")
    plot_sector_tilts(study.sector_tilts["average_active_weight"], figure_dir / "sector_tilts.png")
    plot_active_return_attribution(study.attribution, figure_dir / "attribution.png")


def write_metadata(study: Study, data: MarketData, output_dir: Path) -> None:
    config = study.config
    metadata = {
        "spec": {"lookback_months": config.spec.lookback_months, "skip_months": config.spec.skip_months, "top_n": config.spec.top_n},
        "cost_bps_per_unit_traded": config.cost_bps,
        "execution_lag_days": config.execution_lag,
        "min_history_months": config.min_history_months,
        "universe_size": len(config.universe),
        "price_window": [config.price_start, config.price_end],
        "backtest_window": [study.returns.index.min().date().isoformat(), study.returns.index.max().date().isoformat()],
        "factor_regression_window": list(study.factor_months),
        "inference": {"newey_west_lags": config.nw_lags, "bootstrap_block_months": config.block_size, "bootstrap_samples": config.n_bootstrap, "seed": config.seed},
        "known_data_issues": {ticker: {"history_from": d, "reason": r} for ticker, (d, r) in config.known_data_issues.items()},
        "unreviewed_flagged_moves": int(len(study.unreviewed_moves)),
        "input_hashes": {
            "prices": content_hash(data.raw_prices.loc[: config.price_end]),
            "risk_free": content_hash(data.rate_quotes.loc[: config.price_end]),
            "factors": content_hash(data.factors),
        },
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
