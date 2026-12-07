from __future__ import annotations

import numpy as np
import pandas as pd


def portfolio_returns(asset_returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    weights = weights.reindex(asset_returns.columns).astype(float)
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to 1.")
    holding_values = portfolio_value_path(asset_returns, weights)
    portfolio_value = holding_values.sum(axis=1)
    return portfolio_value.pct_change(fill_method=None).fillna(portfolio_value.iloc[0] - 1).rename("portfolio")


def portfolio_value_path(asset_returns: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    weights = weights.reindex(asset_returns.columns).astype(float)
    return (1 + asset_returns).cumprod().multiply(weights, axis=1)


def ending_weights(asset_returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    holding_values = portfolio_value_path(asset_returns, weights)
    final_values = holding_values.iloc[-1]
    return (final_values / final_values.sum()).rename("ending_weight")


def cumulative_returns(returns: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    return (1 + returns).cumprod() - 1


def annualised_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    growth = (1 + returns).prod()
    years = len(returns) / periods_per_year
    return float(growth ** (1 / years) - 1)


def annualised_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02, periods_per_year: int = 252) -> float:
    excess = annualised_return(returns, periods_per_year) - risk_free_rate
    vol = annualised_volatility(returns, periods_per_year)
    return float(excess / vol) if vol != 0 else np.nan


def sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.02, periods_per_year: int = 252) -> float:
    daily_target = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    downside = np.minimum(returns - daily_target, 0)
    downside_dev = np.sqrt((downside**2).mean()) * np.sqrt(periods_per_year)
    excess = annualised_return(returns, periods_per_year) - risk_free_rate
    return float(excess / downside_dev) if downside_dev != 0 else np.nan


def drawdown(returns: pd.Series) -> pd.Series:
    wealth = (1 + returns).cumprod()
    peak = wealth.cummax()
    return (wealth / peak - 1).rename(returns.name)


def max_drawdown(returns: pd.Series) -> float:
    return float(drawdown(returns).min())


def beta(asset_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    aligned = pd.concat([asset_returns, benchmark_returns], axis=1).dropna()
    cov = aligned.iloc[:, 0].cov(aligned.iloc[:, 1])
    var = aligned.iloc[:, 1].var()
    return float(cov / var)


def tracking_error(active_returns: pd.Series, periods_per_year: int = 252) -> float:
    return float(active_returns.std(ddof=1) * np.sqrt(periods_per_year))


def information_ratio(active_returns: pd.Series, periods_per_year: int = 252) -> float:
    # Active return is an arithmetic difference, so annualise its mean rather than compounding it.
    active_ann = active_returns.mean() * periods_per_year
    te = tracking_error(active_returns, periods_per_year)
    return float(active_ann / te) if te != 0 else np.nan


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical VaR as a positive daily loss at the selected confidence level."""
    return float(-np.quantile(returns, 1 - confidence))


def historical_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    threshold = np.quantile(returns, 1 - confidence)
    tail = returns[returns <= threshold]
    return float(-tail.mean())


def return_contribution(asset_returns: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    aligned_weights = weights.reindex(asset_returns.columns)
    total_growth = (1 + asset_returns).prod() - 1
    contribution = aligned_weights * total_growth
    return pd.DataFrame(
        {
            "weight": aligned_weights,
            "holding_total_return": total_growth,
            "return_contribution": contribution,
        }
    ).sort_values("return_contribution", ascending=False)


def risk_contribution(asset_returns: pd.DataFrame, weights: pd.Series, periods_per_year: int = 252) -> pd.DataFrame:
    weights = weights.reindex(asset_returns.columns).astype(float)
    cov = asset_returns.cov() * periods_per_year
    portfolio_variance = float(weights.T @ cov @ weights)
    portfolio_vol = float(np.sqrt(portfolio_variance))
    marginal = cov @ weights / portfolio_vol
    component = weights * marginal
    percent = component / portfolio_vol
    return pd.DataFrame(
        {
            "weight": weights,
            "marginal_volatility_contribution": marginal,
            "component_volatility_contribution": component,
            "risk_contribution_pct": percent,
        }
    ).sort_values("risk_contribution_pct", ascending=False)


def rolling_return(returns: pd.Series, window: int) -> pd.Series:
    return (1 + returns).rolling(window).apply(np.prod, raw=True) - 1


def performance_summary(
    portfolio: pd.Series,
    benchmark: pd.Series,
    risk_free_rate: float = 0.02,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    active = portfolio - benchmark
    metrics = {
        "annualised_return": annualised_return(portfolio, periods_per_year),
        "annualised_volatility": annualised_volatility(portfolio, periods_per_year),
        "sharpe_ratio": sharpe_ratio(portfolio, risk_free_rate, periods_per_year),
        "sortino_ratio": sortino_ratio(portfolio, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown(portfolio),
        "beta_vs_spy": beta(portfolio, benchmark),
        "total_return": float((1 + portfolio).prod() - 1),
        "spy_total_return": float((1 + benchmark).prod() - 1),
        "excess_total_return_vs_spy": float((1 + portfolio).prod() - (1 + benchmark).prod()),
        "tracking_error": tracking_error(active, periods_per_year),
        "information_ratio": information_ratio(active, periods_per_year),
        "historical_var_95": historical_var(portfolio, 0.95),
        "historical_var_99": historical_var(portfolio, 0.99),
        "historical_cvar_95": historical_cvar(portfolio, 0.95),
        "historical_cvar_99": historical_cvar(portfolio, 0.99),
    }
    return pd.DataFrame({"metric": metrics.keys(), "value": metrics.values()})


def scenario_returns(
    asset_returns: pd.DataFrame,
    benchmark_returns: pd.Series,
    weights: pd.Series,
    scenarios: dict[str, tuple[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scenario_rows = []
    holding_rows = []
    value_path = portfolio_value_path(asset_returns, weights)
    for name, (start, end) in scenarios.items():
        asset_window = asset_returns.loc[start:end]
        bench_window = benchmark_returns.loc[start:end]
        if asset_window.empty or bench_window.empty:
            continue
        start_pos = value_path.index.get_indexer([asset_window.index.min()], method="ffill")[0]
        start_values = value_path.iloc[start_pos - 1] if start_pos > 0 else weights.reindex(asset_window.columns)
        scenario_weights = start_values / start_values.sum()
        holding_total = (1 + asset_window).prod() - 1
        contribution = scenario_weights.reindex(asset_window.columns) * holding_total
        portfolio_total = float(contribution.sum())
        benchmark_total = float((1 + bench_window).prod() - 1)
        scenario_rows.append(
            {
                "scenario": name,
                "start": asset_window.index.min().date().isoformat(),
                "end": asset_window.index.max().date().isoformat(),
                "portfolio_return": portfolio_total,
                "benchmark_return": benchmark_total,
                "relative_return": portfolio_total - benchmark_total,
            }
        )
        for ticker in asset_window.columns:
            holding_rows.append(
                {
                    "scenario": name,
                    "ticker": ticker,
                    "scenario_start_weight": scenario_weights[ticker],
                    "holding_return": holding_total[ticker],
                    "return_contribution": contribution[ticker],
                }
            )
    return pd.DataFrame(scenario_rows), pd.DataFrame(holding_rows)
