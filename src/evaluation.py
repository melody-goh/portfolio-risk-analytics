from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src.backtest import BacktestResult
from src.metrics import (
    annualised_return,
    annualised_volatility,
    beta,
    historical_cvar,
    information_ratio,
    max_drawdown,
    tracking_error,
)

TRADING_DAYS = 252


def daily_risk_free(annual_yield_pct: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Convert a quoted annual T-bill yield in percent into daily returns on the given dates."""
    combined = annual_yield_pct.reindex(annual_yield_pct.index.union(index)).ffill()
    rates = combined.reindex(index).bfill() / 100
    return ((1 + rates) ** (1 / TRADING_DAYS) - 1).rename("risk_free")


def sharpe_ratio(returns: pd.Series, risk_free: pd.Series) -> float:
    excess = returns - risk_free.reindex(returns.index)
    return float(excess.mean() / excess.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sortino_ratio(returns: pd.Series, risk_free: pd.Series) -> float:
    excess = returns - risk_free.reindex(returns.index)
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    return float(excess.mean() / downside * np.sqrt(TRADING_DAYS))


def monthly_returns(daily: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    return (1 + daily).resample("ME").prod() - 1


def performance_table(
    returns: pd.DataFrame,
    market: pd.Series,
    risk_free: pd.Series,
) -> pd.DataFrame:
    rows = {}
    for name, series in returns.items():
        rows[name] = {
            "cagr": annualised_return(series, TRADING_DAYS),
            "volatility": annualised_volatility(series, TRADING_DAYS),
            "sharpe": sharpe_ratio(series, risk_free),
            "sortino": sortino_ratio(series, risk_free),
            "max_drawdown": max_drawdown(series),
            "beta_vs_spy": beta(series, market),
            "daily_cvar_95": historical_cvar(series, 0.95),
            "worst_month": float(monthly_returns(series).min()),
        }
    return pd.DataFrame(rows).T


def newey_west_tstat(values: pd.Series | np.ndarray, lags: int) -> float:
    """t-statistic of the sample mean with Newey-West (Bartlett kernel) standard errors.

    Overlapping or persistent active returns are autocorrelated, which makes the ordinary
    standard error too small. lags=0 reduces to the usual iid t-statistic (with 1/T variance).
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    demeaned = x - x.mean()
    long_run_variance = demeaned @ demeaned / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        long_run_variance += 2 * weight * (demeaned[lag:] @ demeaned[:-lag]) / n
    return float(x.mean() / np.sqrt(long_run_variance / n))


def circular_block_bootstrap(
    data: pd.DataFrame,
    statistic: Callable[[pd.DataFrame], float],
    block_size: int,
    n_samples: int,
    seed: int,
) -> np.ndarray:
    """Resample rows in contiguous blocks (wrapping at the end) and evaluate statistic on each sample.

    Rows are resampled jointly, so a statistic comparing two columns keeps their same-period
    pairing. Blocks preserve short-range dependence such as volatility clustering.
    """
    rng = np.random.default_rng(seed)
    n = len(data)
    n_blocks = int(np.ceil(n / block_size))
    values = data.to_numpy()
    samples = np.empty(n_samples)
    for i in range(n_samples):
        starts = rng.integers(0, n, n_blocks)
        rows = ((starts[:, None] + np.arange(block_size)) % n).ravel()[:n]
        samples[i] = statistic(pd.DataFrame(values[rows], columns=data.columns))
    return samples


def relative_performance(
    strategy: pd.Series,
    benchmark: pd.Series,
    nw_lags: int = 3,
    block_size: int = 6,
    n_bootstrap: int = 5000,
    seed: int = 7,
) -> dict[str, float]:
    """Benchmark-relative statistics, with inference done on monthly active returns."""
    active_daily = strategy - benchmark
    monthly = pd.concat([monthly_returns(strategy), monthly_returns(benchmark)], axis=1, keys=["s", "b"])
    active_monthly = monthly["s"] - monthly["b"]

    def annual_active(sample: pd.DataFrame) -> float:
        return float((sample["s"] - sample["b"]).mean() * 12)

    draws = circular_block_bootstrap(monthly, annual_active, block_size, n_bootstrap, seed)
    return {
        "cagr_difference": annualised_return(strategy) - annualised_return(benchmark),
        "mean_annual_active_return": float(active_monthly.mean() * 12),
        "tracking_error": tracking_error(active_daily),
        "information_ratio": information_ratio(active_daily),
        "monthly_hit_rate": float((active_monthly > 0).mean()),
        "nw_tstat": newey_west_tstat(active_monthly, nw_lags),
        "bootstrap_ci_low": float(np.quantile(draws, 0.025)),
        "bootstrap_ci_high": float(np.quantile(draws, 0.975)),
        "bootstrap_prob_positive": float((draws > 0).mean()),
    }


def breakeven_cost_bps(
    strategy: BacktestResult,
    benchmark: BacktestResult,
    upper_bps: float = 1_000.0,
) -> float:
    """Cost per unit traded at which the strategy's CAGR falls to the benchmark's, both net of that cost.

    Returns 0 if the strategy already trails before costs and inf if it still leads at upper_bps.
    """

    def gap(cost_bps: float) -> float:
        return annualised_return(strategy.net_returns(cost_bps)) - annualised_return(benchmark.net_returns(cost_bps))

    if gap(0.0) <= 0:
        return 0.0
    if gap(upper_bps) > 0:
        return float("inf")
    return float(brentq(gap, 0.0, upper_bps, xtol=0.01))


def period_table(returns: pd.DataFrame, periods: dict[str, tuple[str, str]], strategy: str, benchmark: str) -> pd.DataFrame:
    rows = []
    for label, (start, end) in periods.items():
        window = returns.loc[start:end]
        if window.empty:
            continue
        total = (1 + window).prod() - 1
        rows.append(
            {
                "period": label,
                "start": window.index.min().date().isoformat(),
                "end": window.index.max().date().isoformat(),
                **{f"{name}_return": float(total[name]) for name in returns.columns},
                "active_cagr": annualised_return(window[strategy]) - annualised_return(window[benchmark]),
            }
        )
    return pd.DataFrame(rows)


def calendar_year_returns(returns: pd.DataFrame) -> pd.DataFrame:
    yearly = (1 + returns).groupby(returns.index.year).prod() - 1
    yearly.index.name = "year"
    return yearly


def worst_active_window(strategy: pd.Series, benchmark: pd.Series, months: int = 3) -> dict[str, object]:
    """Worst cumulative underperformance over any run of consecutive calendar months."""
    monthly = pd.concat([monthly_returns(strategy), monthly_returns(benchmark)], axis=1)
    rolling = (1 + monthly).rolling(months).apply(np.prod, raw=True) - 1
    active = (rolling.iloc[:, 0] - rolling.iloc[:, 1]).dropna()
    end = active.idxmin()
    start = monthly.index[monthly.index.get_loc(end) - months + 1]
    return {
        "start_month": start.strftime("%Y-%m"),
        "end_month": end.strftime("%Y-%m"),
        "active_return": float(active.loc[end]),
    }


def rolling_beta(returns: pd.DataFrame, market: pd.Series, window: int = 126) -> pd.DataFrame:
    market = market.reindex(returns.index)
    covariance = returns.rolling(window).cov(market)
    variance = market.rolling(window).var()
    return covariance.div(variance, axis=0).dropna(how="all")


def group_weights(weights: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    labels = pd.Series(groups).reindex(weights.columns)
    if labels.isna().any():
        raise ValueError(f"No group for: {sorted(labels[labels.isna()].index)}")
    return weights.T.groupby(labels).sum().T
