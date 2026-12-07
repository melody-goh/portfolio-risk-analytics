"""Statistics for evaluating backtests against benchmarks.

Sharpe and Sortino ratios here use the mean of daily returns in excess of a time-varying
T-bill rate, the convention in most performance reporting. metrics.sharpe_ratio, used by
the 10-stock risk analysis, instead compares compound annual growth with a constant rate.
The two agree closely when volatility is low and diverge as it rises.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from portfolio_analytics.backtest import BacktestResult
from portfolio_analytics.metrics import (
    annualised_return,
    annualised_volatility,
    beta,
    historical_cvar,
    information_ratio,
    max_drawdown,
    tracking_error,
)

TRADING_DAYS = 252


def daily_risk_free(discount_yield_pct: pd.Series, index: pd.DatetimeIndex, maturity_days: int = 91) -> pd.Series:
    """Daily T-bill returns on the given dates from a quoted bank-discount yield in percent.

    Bills are quoted on a discount basis (^IRX is the 13-week rate), which understates the
    investor's return. The quote is converted to a purchase price, then to an effective
    annual rate, then to a per-trading-day return.
    """
    combined = discount_yield_pct.reindex(discount_yield_pct.index.union(index)).ffill()
    discount = combined.reindex(index).bfill() / 100
    price = 1 - discount * maturity_days / 360
    effective_annual = (1 / price) ** (365 / maturity_days) - 1
    return ((1 + effective_annual) ** (1 / TRADING_DAYS) - 1).rename("risk_free")


def excess_sharpe_ratio(returns: pd.Series, risk_free: pd.Series) -> float:
    excess = returns - risk_free.reindex(returns.index)
    return float(excess.mean() / excess.std(ddof=1) * np.sqrt(TRADING_DAYS))


def excess_sortino_ratio(returns: pd.Series, risk_free: pd.Series) -> float:
    excess = returns - risk_free.reindex(returns.index)
    downside = np.sqrt((np.minimum(excess, 0) ** 2).mean())
    return float(excess.mean() / downside * np.sqrt(TRADING_DAYS))


def monthly_returns(daily: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    return (1 + daily).resample("ME").prod() - 1


def performance_table(returns: pd.DataFrame, market: pd.Series, risk_free: pd.Series) -> pd.DataFrame:
    rows = {}
    for name, series in returns.items():
        rows[name] = {
            "cagr": annualised_return(series, TRADING_DAYS),
            "volatility": annualised_volatility(series, TRADING_DAYS),
            "sharpe": excess_sharpe_ratio(series, risk_free),
            "sortino": excess_sortino_ratio(series, risk_free),
            "max_drawdown": max_drawdown(series),
            "beta_vs_spy": beta(series, market),
            "daily_cvar_95": historical_cvar(series, 0.95),
            "worst_month": float(monthly_returns(series).min()),
        }
    return pd.DataFrame(rows).T


def newey_west_tstat(values: pd.Series | np.ndarray, lags: int) -> float:
    """t-statistic of the sample mean with Newey-West (Bartlett kernel) standard errors.

    Persistent active returns are autocorrelated, which makes the ordinary standard error
    too small. lags=0 reduces to the usual iid t-statistic (with 1/T variance).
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


def _paired_monthly(strategy: pd.Series, benchmark: pd.Series) -> pd.DataFrame:
    return pd.concat([monthly_returns(strategy), monthly_returns(benchmark)], axis=1, keys=["s", "b"])


def _annual_active(sample: pd.DataFrame) -> float:
    return float((sample["s"] - sample["b"]).mean() * 12)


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
    monthly = _paired_monthly(strategy, benchmark)
    active_monthly = monthly["s"] - monthly["b"]
    draws = circular_block_bootstrap(monthly, _annual_active, block_size, n_bootstrap, seed)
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


def inference_sensitivity(
    strategy: pd.Series,
    benchmark: pd.Series,
    lag_choices: Sequence[int],
    block_choices: Sequence[int],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    """How the significance of the active return depends on the dependence assumptions."""
    monthly = _paired_monthly(strategy, benchmark)
    active = monthly["s"] - monthly["b"]
    rows = [{"method": "Newey-West t-statistic", "setting": f"{lags} lag{'s' if lags != 1 else ''}", "result": newey_west_tstat(active, lags)} for lags in lag_choices]
    for block in block_choices:
        draws = circular_block_bootstrap(monthly, _annual_active, block, n_bootstrap, seed)
        rows.append({"method": "Bootstrap share of samples above zero", "setting": f"{block}-month blocks", "result": float((draws > 0).mean())})
    return pd.DataFrame(rows)


def years_to_detect(information_ratio: float, significance: float = 0.05, power: float = 0.8) -> float:
    """Years of data needed to detect an edge with this information ratio.

    Treats annual active returns as independent, so it is a lower bound when they are
    positively autocorrelated. power=0.5 gives the sample at which the expected t-statistic
    just reaches the critical value.
    """
    z = norm.ppf(1 - significance / 2) + norm.ppf(power)
    return float((z / information_ratio) ** 2)


def minimum_detectable_edge(tracking_error: float, years: float, significance: float = 0.05, power: float = 0.8) -> float:
    """Smallest annual active return a sample of this length detects with the given power."""
    z = norm.ppf(1 - significance / 2) + norm.ppf(power)
    return float(z * tracking_error / np.sqrt(years))


def bonferroni_critical_value(n_tests: int, significance: float = 0.05) -> float:
    """Two-sided critical t-value that keeps the chance of any false positive at significance."""
    return float(norm.ppf(1 - significance / (2 * n_tests)))


def breakeven_cost_bps(strategy: BacktestResult, benchmark: BacktestResult, upper_bps: float = 1_000.0) -> float:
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


def equal_weight_group_returns(asset_returns: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    """Daily return of an equally weighted, daily rebalanced basket of the stocks trading in each group."""
    labels = pd.Series(groups).reindex(asset_returns.columns)
    return asset_returns.T.groupby(labels).mean().T


def brinson_attribution(
    portfolio_weights: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    groups: dict[str, str],
) -> pd.DataFrame:
    """Daily Brinson-Fachler split of active return into sector allocation and stock selection.

    Weights are end-of-day holdings, so each day's return is earned on the previous day's
    weights. Allocation credits overweighting sectors that beat the benchmark as a whole;
    selection credits holding stocks that beat the benchmark's stocks in the same sector
    (the interaction term is included in selection). For every day the two sum exactly to
    the portfolio's return minus the benchmark's, before costs.

    Returns columns ("allocation", sector) and ("selection", sector).
    """
    tickers = sorted(set(portfolio_weights.columns) | set(benchmark_weights.columns))
    dates = portfolio_weights.index.intersection(benchmark_weights.index)
    held = portfolio_weights.reindex(index=dates, columns=tickers, fill_value=0.0).shift(1).iloc[1:]
    benchmark = benchmark_weights.reindex(index=dates, columns=tickers, fill_value=0.0).shift(1).iloc[1:]
    returns = asset_returns.reindex(index=held.index, columns=tickers).fillna(0.0)

    labels = pd.Series(groups).reindex(tickers)
    if labels.isna().any():
        raise ValueError(f"No group for: {sorted(labels[labels.isna()].index)}")

    def by_group(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.T.groupby(labels).sum().T

    held_weight, benchmark_weight = by_group(held), by_group(benchmark)
    if ((held_weight > 0) & (benchmark_weight <= 0)).any().any():
        raise ValueError("The portfolio holds a sector the benchmark does not, so selection cannot be measured against it.")
    benchmark_sector_return = by_group(benchmark * returns) / benchmark_weight.where(benchmark_weight > 0)
    held_sector_return = (by_group(held * returns) / held_weight.where(held_weight > 0)).fillna(benchmark_sector_return)
    benchmark_return = (benchmark * returns).sum(axis=1)

    allocation = (held_weight - benchmark_weight) * benchmark_sector_return.sub(benchmark_return, axis=0)
    selection = held_weight * (held_sector_return - benchmark_sector_return)
    return pd.concat({"allocation": allocation.fillna(0.0), "selection": selection.fillna(0.0)}, axis=1)


def active_sector_deviation(portfolio_weights: pd.DataFrame, benchmark_weights: pd.DataFrame, groups: dict[str, str]) -> pd.Series:
    """Share of the portfolio that would have to move to match the benchmark's sector weights."""
    difference = group_weights(portfolio_weights, groups) - group_weights(benchmark_weights.loc[portfolio_weights.index], groups)
    return difference.abs().sum(axis=1) / 2


@dataclass(frozen=True)
class RegressionFit:
    coefficients: pd.DataFrame
    r_squared: float
    n_obs: int


def ols_newey_west(y: pd.Series, regressors: pd.DataFrame, lags: int) -> RegressionFit:
    """OLS with an intercept and Newey-West (Bartlett kernel) standard errors.

    Regressing on the intercept alone reproduces newey_west_tstat for the mean.
    """
    data = pd.concat([y, regressors], axis=1, join="inner").dropna()
    target = data.iloc[:, 0].to_numpy()
    design = np.column_stack([np.ones(len(data)), data.iloc[:, 1:].to_numpy()])

    xtx_inv = np.linalg.inv(design.T @ design)
    coef = xtx_inv @ design.T @ target
    residuals = target - design @ coef
    scores = design * residuals[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        autocovariance = scores[lag:].T @ scores[:-lag]
        meat += weight * (autocovariance + autocovariance.T)
    std_error = np.sqrt(np.diag(xtx_inv @ meat @ xtx_inv))

    names = ["alpha", *regressors.columns]
    coefficients = pd.DataFrame({"coef": coef, "std_error": std_error, "t_stat": coef / std_error}, index=names)
    total = target - target.mean()
    return RegressionFit(coefficients, float(1 - residuals @ residuals / (total @ total)), len(data))


def factor_exposures(
    monthly: pd.DataFrame,
    factors: pd.DataFrame,
    excess_of_risk_free: list[str],
    factor_names: tuple[str, ...] = ("MKT", "SMB", "HML", "UMD"),
    lags: int = 3,
) -> pd.DataFrame:
    """Factor loadings for each column of monthly returns; alpha is reported per year.

    Columns listed in excess_of_risk_free are long-only portfolios and have the T-bill
    rate subtracted first. Other columns, such as a strategy-minus-benchmark spread, are
    already self-financing and are regressed as they are.
    """
    regressors = factors[list(factor_names)]
    rows = []
    for name, series in monthly.items():
        target = series - factors["RF"] if name in excess_of_risk_free else series
        fit = ols_newey_west(target.rename(name), regressors, lags)
        for term, values in fit.coefficients.iterrows():
            scale = 12 if term == "alpha" else 1
            rows.append(
                {
                    "series": name,
                    "term": term,
                    "coef": values["coef"] * scale,
                    "t_stat": values["t_stat"],
                    "r_squared": fit.r_squared,
                    "n_months": fit.n_obs,
                }
            )
    return pd.DataFrame(rows)
