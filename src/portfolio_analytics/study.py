"""The momentum study: configuration, market inputs and every number reported in BACKTEST.md.

build_study is a pure function of its inputs. Downloading happens in load_market_data, so the
whole study can run offline on synthetic data in tests.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_analytics.backtest import BacktestResult, run_backtest
from portfolio_analytics.data import (
    clean_panel_prices,
    download_adjusted_prices,
    download_french_factors,
    panel_quality_report,
    spinoff_adjustment_check,
)
from portfolio_analytics.evaluation import (
    active_sector_deviation,
    bonferroni_critical_value,
    breakeven_cost_bps,
    brinson_attribution,
    calendar_year_returns,
    daily_risk_free,
    equal_weight_group_returns,
    factor_exposures,
    group_weights,
    inference_sensitivity,
    minimum_detectable_edge,
    monthly_returns,
    newey_west_tstat,
    performance_table,
    period_table,
    relative_performance,
    rolling_beta,
    worst_active_window,
    years_to_detect,
)
from portfolio_analytics.metrics import annualised_return, risk_contribution
from portfolio_analytics.signals import MomentumSpec, eligible_universe, equal_weights_of, month_end_dates
from portfolio_analytics.universe import (
    BENCHMARK,
    KNOWN_DATA_ISSUES,
    PRICE_END,
    PRICE_START,
    REVIEWED_MOVES,
    RISK_FREE_PROXY,
    SPINOFF_CHECKS,
    UNIVERSE,
)

MOMENTUM, EQUAL_WEIGHT, SPY = "Momentum", "Equal weight", "SPY"
SPREAD = "Momentum minus equal weight"
SECTOR_RELATIVE = "Sector-relative momentum"
SECTOR_RELATIVE_SPREAD = "Sector-relative minus equal weight"
BEFORE_COSTS = " before costs"

PRICE_FILE, RATE_FILE, FACTOR_FILE = "universe_prices.csv", "risk_free.csv", "ff_factors_monthly.csv"


def default_periods(end: str) -> dict[str, tuple[str, str]]:
    return {
        "2005-2007 pre-crisis": ("2005-01-01", "2007-12-31"),
        "2008-2009 crisis and rebound": ("2008-01-01", "2009-12-31"),
        "2010-2019 expansion": ("2010-01-01", "2019-12-31"),
        "2020-2021 pandemic": ("2020-01-01", "2021-12-31"),
        "2022-2026 rate cycle": ("2022-01-01", end),
    }


@dataclass(frozen=True)
class StudyConfig:
    """Everything that defines a run. The defaults are the headline study, fixed before results were seen."""

    spec: MomentumSpec = MomentumSpec(lookback_months=12, skip_months=1, top_n=20)
    cost_bps: float = 10.0
    execution_lag: int = 1
    min_history_months: int = 12
    universe: Mapping[str, str] = field(default_factory=lambda: dict(UNIVERSE))
    benchmark: str = BENCHMARK
    risk_free_proxy: str = RISK_FREE_PROXY
    price_start: str = PRICE_START
    price_end: str = PRICE_END
    periods: Mapping[str, tuple[str, str]] = field(default_factory=lambda: default_periods(PRICE_END))
    robustness_lookbacks: tuple[int, ...] = (6, 9, 12)
    robustness_top_n: tuple[int, ...] = (10, 20, 30)
    cost_grid_bps: tuple[float, ...] = (0, 5, 10, 20, 30, 50)
    nw_lags: int = 3
    block_size: int = 6
    lag_choices: tuple[int, ...] = (0, 1, 3, 6, 12)
    block_choices: tuple[int, ...] = (1, 3, 6, 12)
    n_bootstrap: int = 5000
    seed: int = 7
    move_threshold: float = 0.5
    known_data_issues: Mapping[str, tuple[str, str]] = field(default_factory=lambda: dict(KNOWN_DATA_ISSUES))
    reviewed_moves: Mapping[tuple[str, str], str] = field(default_factory=lambda: dict(REVIEWED_MOVES))
    spinoff_checks: tuple[tuple[str, str, str], ...] = SPINOFF_CHECKS

    @property
    def tickers(self) -> list[str]:
        return sorted(self.universe)


@dataclass(frozen=True)
class MarketData:
    raw_prices: pd.DataFrame
    rate_quotes: pd.Series
    factors: pd.DataFrame


@dataclass(frozen=True)
class CrashAnalysis:
    start_month: str
    end_month: str
    active_return: float
    book_by_sector: pd.Series
    beta_before: pd.Series
    sector_returns: pd.Series


@dataclass(frozen=True)
class Study:
    config: StudyConfig
    quality: pd.DataFrame
    spinoffs: pd.DataFrame
    momentum: BacktestResult
    equal_weight: BacktestResult
    returns: pd.DataFrame
    performance: pd.DataFrame
    relative: pd.DataFrame
    inference: pd.DataFrame
    power: dict[str, float]
    factors: pd.DataFrame
    spread_umd_correlation: float
    factor_months: tuple[str, str]
    costs: pd.DataFrame
    breakeven_bps: float
    periods: pd.DataFrame
    calendar: pd.DataFrame
    crash: CrashAnalysis
    robustness: pd.DataFrame
    bonferroni_t: float
    betas: pd.DataFrame
    sector_tilts: pd.DataFrame
    sector_cagr: pd.Series
    latest_holdings: pd.DataFrame
    latest_sector_risk: pd.DataFrame
    sector_relative: BacktestResult
    attribution: pd.DataFrame
    attribution_by_sector: pd.DataFrame
    sector_comparison: pd.DataFrame
    spread_correlation: float

    @property
    def years(self) -> float:
        return len(self.returns) / 252

    @property
    def unreviewed_moves(self) -> pd.DataFrame:
        """Flagged price moves, from either data check, that nobody has explained yet."""
        flagged = self.quality[self.quality["flagged_for_review"] & (self.quality["review_note"] == "")]
        spinoffs = self.spinoffs[self.spinoffs["suspicious"] & (self.spinoffs["review_note"] == "")] if not self.spinoffs.empty else self.spinoffs
        return pd.concat(
            [
                pd.DataFrame({"ticker": flagged["ticker"], "date": flagged["largest_move_date"], "check": "large move"}),
                pd.DataFrame({"ticker": spinoffs.get("ticker", []), "date": spinoffs.get("largest_move_date", []), "check": "spin-off"}),
            ],
            ignore_index=True,
        )


def load_market_data(config: StudyConfig, data_dir: Path, refresh: bool = False) -> MarketData:
    end = (pd.Timestamp(config.price_end) + pd.Timedelta(days=1)).date().isoformat()
    symbols = [*config.tickers, config.benchmark]
    prices = download_adjusted_prices(symbols, config.price_start, end, cache_path=data_dir / PRICE_FILE, use_cache=not refresh)
    rates = download_adjusted_prices([config.risk_free_proxy], config.price_start, end, cache_path=data_dir / RATE_FILE, use_cache=not refresh)
    factors = download_french_factors(data_dir / FACTOR_FILE, use_cache=not refresh)
    return MarketData(raw_prices=prices, rate_quotes=rates[config.risk_free_proxy].dropna(), factors=factors)


def build_study(data: MarketData, config: StudyConfig) -> Study:
    universe = config.tickers
    raw = data.raw_prices.loc[: config.price_end, [*universe, config.benchmark]]
    cutoffs = {ticker: first_date for ticker, (first_date, _) in config.known_data_issues.items()}
    prices = clean_panel_prices(raw, required=[config.benchmark], history_cutoffs=cutoffs)
    quality = panel_quality_report(raw, prices, config.move_threshold)
    quality["review_note"] = _review_notes(quality, config.reviewed_moves)
    spinoffs = spinoff_adjustment_check(prices, config.spinoff_checks)
    if not spinoffs.empty:
        spinoffs["review_note"] = _review_notes(spinoffs, config.reviewed_moves)

    stock_prices = prices[universe]
    daily = prices.pct_change(fill_method=None)
    asset_returns = daily[universe]

    signal_dates = month_end_dates(prices.index)
    eligible = eligible_universe(stock_prices, signal_dates, config.min_history_months)
    headline_targets = config.spec.target_weights(stock_prices, signal_dates, eligible)
    start = headline_targets.index[0]

    momentum = run_backtest(asset_returns, headline_targets, config.cost_bps, config.execution_lag, name=MOMENTUM)
    equal_weight = run_backtest(asset_returns, equal_weights_of(eligible).loc[start:], config.cost_bps, config.execution_lag, name=EQUAL_WEIGHT)

    index = momentum.returns.index
    spy = daily[config.benchmark].loc[index].rename(SPY)
    risk_free = daily_risk_free(data.rate_quotes, index)
    returns = pd.concat([momentum.returns, equal_weight.returns, spy], axis=1)
    betas = rolling_beta(returns[[MOMENTUM, EQUAL_WEIGHT]], spy)

    relative = pd.DataFrame(
        {
            "Momentum vs equal weight": _relative(returns[MOMENTUM], returns[EQUAL_WEIGHT], config),
            "Momentum vs SPY": _relative(returns[MOMENTUM], returns[SPY], config),
            "Equal weight vs SPY": _relative(returns[EQUAL_WEIGHT], returns[SPY], config),
        }
    ).T
    monthly = monthly_returns(returns)
    monthly[SPREAD] = monthly[MOMENTUM] - monthly[EQUAL_WEIGHT]
    overlap = monthly.index.intersection(data.factors.index)
    robustness = _robustness_grid(config, stock_prices, asset_returns, signal_dates, eligible, start, returns[EQUAL_WEIGHT])
    latest_holdings, latest_sector_risk = _latest_risk(momentum, asset_returns, config.universe)

    sector_spec = replace(config.spec, sector_relative=True)
    sector_targets = sector_spec.target_weights(stock_prices, signal_dates, eligible, config.universe).loc[start:]
    sector_relative = run_backtest(asset_returns, sector_targets, config.cost_bps, config.execution_lag, name=SECTOR_RELATIVE)
    if not sector_relative.returns.index.equals(index):
        raise ValueError("Sector-relative backtest does not cover the same dates as the headline backtest.")
    sector_spread = (monthly_returns(sector_relative.returns) - monthly[EQUAL_WEIGHT]).rename(SECTOR_RELATIVE_SPREAD)
    attribution = {
        name: brinson_attribution(result.weights, equal_weight.weights, asset_returns, dict(config.universe))
        for name, result in ((MOMENTUM, momentum), (SECTOR_RELATIVE, sector_relative))
    }
    factors = factor_exposures(monthly, data.factors, excess_of_risk_free=[MOMENTUM, EQUAL_WEIGHT, SPY], lags=config.nw_lags)
    spread_factors = pd.concat(
        [factors, factor_exposures(sector_spread.to_frame(), data.factors, excess_of_risk_free=[], lags=config.nw_lags)], ignore_index=True
    )

    return Study(
        config=config,
        quality=quality,
        spinoffs=spinoffs,
        momentum=momentum,
        equal_weight=equal_weight,
        returns=returns,
        performance=_performance(momentum, equal_weight, returns, spy, risk_free),
        relative=relative,
        inference=inference_sensitivity(
            returns[MOMENTUM], returns[EQUAL_WEIGHT], config.lag_choices, config.block_choices, config.n_bootstrap, config.seed
        ),
        power=_power(relative.loc["Momentum vs equal weight"], len(returns) / 252),
        factors=factors,
        spread_umd_correlation=float(monthly.loc[overlap, SPREAD].corr(data.factors.loc[overlap, "UMD"])),
        factor_months=(overlap.min().strftime("%Y-%m"), overlap.max().strftime("%Y-%m")),
        costs=_cost_grid(momentum, equal_weight, config.cost_grid_bps),
        breakeven_bps=breakeven_cost_bps(momentum, equal_weight),
        periods=period_table(returns, dict(config.periods), MOMENTUM, EQUAL_WEIGHT),
        calendar=calendar_year_returns(returns),
        crash=_crash_analysis(momentum, returns, betas, asset_returns, config.universe),
        robustness=robustness,
        bonferroni_t=bonferroni_critical_value(len(robustness)),
        betas=betas,
        sector_tilts=_sector_tilts(momentum, equal_weight, signal_dates, config.universe),
        sector_cagr=_sector_cagr(asset_returns.loc[index], config.universe),
        latest_holdings=latest_holdings,
        latest_sector_risk=latest_sector_risk,
        sector_relative=sector_relative,
        attribution=attribution[MOMENTUM],
        attribution_by_sector=_attribution_by_sector(attribution[MOMENTUM]),
        sector_comparison=_sector_comparison(
            {MOMENTUM: momentum, SECTOR_RELATIVE: sector_relative}, equal_weight, attribution, spread_factors, signal_dates, config
        ),
        spread_correlation=float(monthly[SPREAD].corr(sector_spread)),
    )


def _review_notes(checks: pd.DataFrame, reviewed: Mapping[tuple[str, str], str]) -> list[str]:
    return [reviewed.get((ticker, day), "") for ticker, day in zip(checks["ticker"], checks["largest_move_date"], strict=True)]


def _attribution_by_sector(daily: pd.DataFrame) -> pd.DataFrame:
    """Average annual allocation and selection effect per sector, before costs."""
    table = pd.DataFrame({effect: daily[effect].mean() * 252 for effect in ("allocation", "selection")})
    table["total"] = table.sum(axis=1)
    table.index.name = "sector"
    return table.sort_values("total", ascending=False)


def _sector_comparison(
    strategies: dict[str, BacktestResult],
    equal_weight: BacktestResult,
    attribution: dict[str, pd.DataFrame],
    spread_factors: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    config: StudyConfig,
) -> pd.DataFrame:
    """Headline and sector-relative momentum side by side, each measured against equal weight."""
    loadings = spread_factors.set_index(["series", "term"])
    spreads = {MOMENTUM: SPREAD, SECTOR_RELATIVE: SECTOR_RELATIVE_SPREAD}
    rows = {}
    for name, result in strategies.items():
        relative = _relative(result.returns, equal_weight.returns, config)
        effects = attribution[name].T.groupby(level=0).sum().T.resample("ME").sum()
        month_ends = result.weights.index[result.weights.index.isin(signal_dates)]
        rows[name] = {
            "cagr": annualised_return(result.returns),
            "cagr_difference": relative["cagr_difference"],
            "nw_tstat": relative["nw_tstat"],
            "bootstrap_ci_low": relative["bootstrap_ci_low"],
            "bootstrap_ci_high": relative["bootstrap_ci_high"],
            "tracking_error": relative["tracking_error"],
            "allocation_effect": float(effects["allocation"].mean() * 12),
            "allocation_tstat": newey_west_tstat(effects["allocation"], config.nw_lags),
            "selection_effect": float(effects["selection"].mean() * 12),
            "selection_tstat": newey_west_tstat(effects["selection"], config.nw_lags),
            "umd_loading": float(loadings.loc[(spreads[name], "UMD"), "coef"]),
            "umd_tstat": float(loadings.loc[(spreads[name], "UMD"), "t_stat"]),
            "alpha": float(loadings.loc[(spreads[name], "alpha"), "coef"]),
            "alpha_tstat": float(loadings.loc[(spreads[name], "alpha"), "t_stat"]),
            "sector_deviation": float(active_sector_deviation(result.weights.loc[month_ends], equal_weight.weights, dict(config.universe)).mean()),
            "annual_turnover": result.annual_turnover(),
        }
    table = pd.DataFrame(rows).T
    table.index.name = "strategy"
    return table


def _relative(strategy: pd.Series, benchmark: pd.Series, config: StudyConfig) -> dict[str, float]:
    return relative_performance(strategy, benchmark, config.nw_lags, config.block_size, config.n_bootstrap, config.seed)


def _performance(
    momentum: BacktestResult,
    equal_weight: BacktestResult,
    returns: pd.DataFrame,
    market: pd.Series,
    risk_free: pd.Series,
) -> pd.DataFrame:
    gross = pd.concat([momentum.gross_returns, equal_weight.gross_returns], axis=1).add_suffix(BEFORE_COSTS)
    table = pd.concat([performance_table(returns, market, risk_free), performance_table(gross, market, risk_free)])
    turnover = {MOMENTUM: momentum.annual_turnover(), EQUAL_WEIGHT: equal_weight.annual_turnover()}
    table["annual_turnover"] = pd.Series({**turnover, **{name + BEFORE_COSTS: value for name, value in turnover.items()}})
    table.index.name = "series"
    return table


def _power(comparison: pd.Series, years: float) -> dict[str, float]:
    ratio = float(comparison["information_ratio"])
    return {
        "information_ratio": ratio,
        "sample_years": years,
        "years_to_significance": years_to_detect(ratio, power=0.5) if ratio > 0 else float("inf"),
        "years_for_80pct_power": years_to_detect(ratio, power=0.8) if ratio > 0 else float("inf"),
        "minimum_detectable_edge": minimum_detectable_edge(float(comparison["tracking_error"]), years),
    }


def _cost_grid(momentum: BacktestResult, equal_weight: BacktestResult, costs: tuple[float, ...]) -> pd.DataFrame:
    rows = []
    for bps in costs:
        mom, ew = annualised_return(momentum.net_returns(bps)), annualised_return(equal_weight.net_returns(bps))
        rows.append({"cost_bps": bps, "momentum_cagr": mom, "equal_weight_cagr": ew, "active_cagr": mom - ew})
    return pd.DataFrame(rows)


def _robustness_grid(
    config: StudyConfig,
    prices: pd.DataFrame,
    asset_returns: pd.DataFrame,
    dates: pd.DatetimeIndex,
    eligible: pd.DataFrame,
    start: pd.Timestamp,
    benchmark: pd.Series,
) -> pd.DataFrame:
    rows = []
    for lookback in config.robustness_lookbacks:
        for top_n in config.robustness_top_n:
            spec = MomentumSpec(lookback_months=lookback, skip_months=config.spec.skip_months, top_n=top_n)
            targets = spec.target_weights(prices, dates, eligible).loc[start:]
            result = run_backtest(asset_returns, targets, config.cost_bps, config.execution_lag)
            net = result.returns
            active = monthly_returns(net) - monthly_returns(benchmark.reindex(net.index))
            rows.append(
                {
                    "lookback_months": lookback,
                    "top_n": top_n,
                    "headline": spec == config.spec,
                    "cagr": annualised_return(net),
                    "active_cagr_vs_equal_weight": annualised_return(net) - annualised_return(benchmark.reindex(net.index)),
                    "nw_tstat": newey_west_tstat(active, config.nw_lags),
                    "annual_turnover": result.annual_turnover(),
                }
            )
    return pd.DataFrame(rows)


def _crash_analysis(
    momentum: BacktestResult,
    returns: pd.DataFrame,
    betas: pd.DataFrame,
    asset_returns: pd.DataFrame,
    sectors: Mapping[str, str],
) -> CrashAnalysis:
    """The worst three months against equal weight: what was held going in, and what led the market."""
    window = worst_active_window(returns[MOMENTUM], returns[EQUAL_WEIGHT], months=3)
    start = pd.Timestamp(f"{window['start_month']}-01")
    end = pd.Timestamp(f"{window['end_month']}-01") + pd.offsets.MonthEnd(0)

    trade_dates = momentum.trades["trade_date"]
    last_trade = trade_dates[trade_dates < start]
    book_date = last_trade.iloc[-1] if not last_trade.empty else trade_dates.iloc[0]
    book = group_weights(momentum.weights.loc[[book_date]], dict(sectors)).iloc[0]

    before = betas.loc[: start - pd.Timedelta(days=1)]
    sector_daily = equal_weight_group_returns(asset_returns.loc[start:end], dict(sectors))
    return CrashAnalysis(
        start_month=str(window["start_month"]),
        end_month=str(window["end_month"]),
        active_return=float(window["active_return"]),
        book_by_sector=book[book > 0].sort_values(ascending=False),
        beta_before=before.iloc[-1] if not before.empty else pd.Series(np.nan, index=betas.columns),
        sector_returns=((1 + sector_daily).prod() - 1).sort_values(ascending=False),
    )


def _sector_tilts(
    momentum: BacktestResult,
    equal_weight: BacktestResult,
    signal_dates: pd.DatetimeIndex,
    sectors: Mapping[str, str],
) -> pd.DataFrame:
    month_ends = momentum.weights.index[momentum.weights.index.isin(signal_dates)]
    tilts = pd.DataFrame(
        {
            "momentum": group_weights(momentum.weights.loc[month_ends], dict(sectors)).mean(),
            "equal_weight": group_weights(equal_weight.weights.loc[month_ends], dict(sectors)).mean(),
        }
    )
    tilts["average_active_weight"] = tilts["momentum"] - tilts["equal_weight"]
    tilts.index.name = "sector"
    return tilts.sort_values("average_active_weight")


def _sector_cagr(asset_returns: pd.DataFrame, sectors: Mapping[str, str]) -> pd.Series:
    by_sector = equal_weight_group_returns(asset_returns, dict(sectors)).apply(annualised_return)
    by_sector["All stocks"] = annualised_return(asset_returns.mean(axis=1))
    return by_sector.sort_values(ascending=False)


def _latest_risk(
    result: BacktestResult,
    asset_returns: pd.DataFrame,
    sectors: Mapping[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Covariance-based risk contribution of the current holdings over the trailing year."""
    last_trade = result.trades["trade_date"].iloc[-1]
    weights = result.weights.loc[last_trade]
    weights = weights[weights > 0]
    trailing = asset_returns.loc[:last_trade, weights.index].iloc[-252:]
    contributions = risk_contribution(trailing, weights)
    contributions.insert(0, "sector", contributions.index.map(dict(sectors)))
    contributions.index.name = "ticker"
    by_sector = contributions.groupby("sector")[["weight", "risk_contribution_pct"]].sum()
    return contributions, by_sector.sort_values("risk_contribution_pct", ascending=False)
