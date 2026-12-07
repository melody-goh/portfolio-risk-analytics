from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

import numpy as np
import pandas as pd

sys.path.append(str(ROOT))

from src.backtest import BacktestResult, run_backtest
from src.data import clean_panel_prices, download_adjusted_prices, panel_quality_report
from src.evaluation import (
    breakeven_cost_bps,
    calendar_year_returns,
    daily_risk_free,
    group_weights,
    monthly_returns,
    performance_table,
    period_table,
    relative_performance,
    rolling_beta,
    worst_active_window,
)
from src.metrics import annualised_return, risk_contribution
from src.signals import MomentumSpec, eligible_universe, equal_weights_of, month_end_dates
from src.visualisation import (
    plot_backtest_drawdowns,
    plot_backtest_growth,
    plot_calendar_active_returns,
    plot_cost_sensitivity,
    plot_robustness_grid,
    plot_rolling_beta,
    plot_sector_tilts,
)
from src.universe import BENCHMARK, KNOWN_DATA_ISSUES, PRICE_END, PRICE_START, RISK_FREE_PROXY, UNIVERSE, tickers

OUTPUTS = ROOT / "outputs" / "backtest"
FIGURES = OUTPUTS / "figures"
PRICE_CACHE = ROOT / "data" / "universe_prices.csv"
RATE_CACHE = ROOT / "data" / "risk_free.csv"

# Fixed before looking at results. The grid below is a robustness check, not a search.
HEADLINE = MomentumSpec(lookback_months=12, skip_months=1, top_n=20)
COST_BPS = 10.0
EXECUTION_LAG = 1
MIN_HISTORY_MONTHS = 12
ROBUSTNESS_LOOKBACKS = (6, 9, 12)
ROBUSTNESS_TOP_N = (10, 20, 30)
COST_GRID_BPS = (0, 5, 10, 20, 30, 50)
PERIODS = {
    "2005-2007 pre-crisis": ("2005-01-01", "2007-12-31"),
    "2008-2009 crisis and rebound": ("2008-01-01", "2009-12-31"),
    "2010-2019 expansion": ("2010-01-01", "2019-12-31"),
    "2020-2021 pandemic": ("2020-01-01", "2021-12-31"),
    "2022-2026 rate cycle": ("2022-01-01", PRICE_END),
}

MOMENTUM, EQUAL_WEIGHT, SPY = "Momentum", "Equal weight", "SPY"


@dataclass
class Study:
    quality: pd.DataFrame
    momentum: BacktestResult
    equal_weight: BacktestResult
    returns: pd.DataFrame
    performance: pd.DataFrame
    relative: pd.DataFrame
    costs: pd.DataFrame
    breakeven_bps: float
    periods: pd.DataFrame
    calendar: pd.DataFrame
    worst_window: dict[str, object]
    robustness: pd.DataFrame
    betas: pd.DataFrame
    sector_tilts: pd.DataFrame
    latest_holdings: pd.DataFrame
    latest_sector_risk: pd.DataFrame


def exclusive_end(date: str) -> str:
    return (pd.Timestamp(date) + pd.Timedelta(days=1)).date().isoformat()


def load_prices() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    symbols = tickers() + [BENCHMARK]
    raw = download_adjusted_prices(symbols, PRICE_START, exclusive_end(PRICE_END), cache_path=PRICE_CACHE)
    raw = raw.loc[:PRICE_END]
    cutoffs = {ticker: first_date for ticker, (first_date, _) in KNOWN_DATA_ISSUES.items()}
    prices = clean_panel_prices(raw, required=[BENCHMARK], history_cutoffs=cutoffs)
    quality = panel_quality_report(raw, prices)

    rates = download_adjusted_prices([RISK_FREE_PROXY], PRICE_START, exclusive_end(PRICE_END), cache_path=RATE_CACHE)
    return prices, quality, rates[RISK_FREE_PROXY].dropna()


def momentum_targets(spec: MomentumSpec, prices: pd.DataFrame, dates: pd.DatetimeIndex, eligible: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    return spec.target_weights(prices, dates, eligible).loc[start:]


def robustness_grid(prices: pd.DataFrame, asset_returns: pd.DataFrame, dates: pd.DatetimeIndex, eligible: pd.DataFrame, start: pd.Timestamp, benchmark: pd.Series) -> pd.DataFrame:
    rows = []
    for lookback in ROBUSTNESS_LOOKBACKS:
        for top_n in ROBUSTNESS_TOP_N:
            spec = MomentumSpec(lookback_months=lookback, skip_months=1, top_n=top_n)
            result = run_backtest(asset_returns, momentum_targets(spec, prices, dates, eligible, start), COST_BPS, EXECUTION_LAG)
            net = result.returns
            rows.append(
                {
                    "lookback_months": lookback,
                    "top_n": top_n,
                    "headline": spec == HEADLINE,
                    "cagr": annualised_return(net),
                    "active_cagr_vs_equal_weight": annualised_return(net) - annualised_return(benchmark.reindex(net.index)),
                    "annual_turnover": result.annual_turnover(),
                }
            )
    return pd.DataFrame(rows)


def latest_risk_view(result: BacktestResult, asset_returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Covariance-based risk contribution of the current holdings over the trailing year."""
    last_trade = result.trades["trade_date"].iloc[-1]
    weights = result.weights.loc[last_trade]
    weights = weights[weights > 0]
    trailing = asset_returns.loc[:last_trade, weights.index].iloc[-252:]
    contributions = risk_contribution(trailing, weights)
    contributions.insert(0, "sector", contributions.index.map(UNIVERSE))
    sector_risk = (
        contributions.groupby("sector")[["weight", "risk_contribution_pct"]].sum().sort_values("risk_contribution_pct", ascending=False)
    )
    return contributions, sector_risk


def build_study() -> Study:
    prices, quality, rate_quotes = load_prices()
    universe = tickers()
    stock_prices = prices[universe]
    daily = prices.pct_change(fill_method=None)
    asset_returns = daily[universe]

    signal_dates = month_end_dates(prices.index)
    eligible = eligible_universe(stock_prices, signal_dates, MIN_HISTORY_MONTHS)
    headline_targets = HEADLINE.target_weights(stock_prices, signal_dates, eligible)
    start = headline_targets.index[0]
    equal_targets = equal_weights_of(eligible).loc[start:]

    momentum = run_backtest(asset_returns, headline_targets, COST_BPS, EXECUTION_LAG, name=MOMENTUM)
    equal_weight = run_backtest(asset_returns, equal_targets, COST_BPS, EXECUTION_LAG, name=EQUAL_WEIGHT)

    index = momentum.returns.index
    spy = daily[BENCHMARK].loc[index].rename(SPY)
    risk_free = daily_risk_free(rate_quotes, index)
    returns = pd.concat([momentum.returns, equal_weight.returns, spy], axis=1)
    gross = pd.concat([momentum.gross_returns, equal_weight.gross_returns, spy], axis=1)

    performance = pd.concat(
        [
            performance_table(returns, spy, risk_free).assign(costs="net"),
            performance_table(gross[[MOMENTUM, EQUAL_WEIGHT]], spy, risk_free).assign(costs="gross"),
        ]
    )
    performance.loc[SPY, "costs"] = "n/a"
    performance["annual_turnover"] = pd.Series(
        {MOMENTUM: momentum.annual_turnover(), EQUAL_WEIGHT: equal_weight.annual_turnover()}
    )

    relative = pd.DataFrame(
        {
            "Momentum vs equal weight": relative_performance(returns[MOMENTUM], returns[EQUAL_WEIGHT]),
            "Momentum vs SPY": relative_performance(returns[MOMENTUM], returns[SPY]),
            "Equal weight vs SPY": relative_performance(returns[EQUAL_WEIGHT], returns[SPY]),
        }
    ).T

    cost_rows = []
    for bps in COST_GRID_BPS:
        mom, ew = momentum.net_returns(bps), equal_weight.net_returns(bps)
        cost_rows.append(
            {
                "cost_bps": bps,
                "momentum_cagr": annualised_return(mom),
                "equal_weight_cagr": annualised_return(ew),
                "active_cagr": annualised_return(mom) - annualised_return(ew),
            }
        )

    month_end_weights = momentum.weights.loc[momentum.weights.index.isin(signal_dates)]
    ew_month_end = equal_weight.weights.loc[month_end_weights.index]
    sector_tilts = pd.DataFrame(
        {
            "momentum": group_weights(month_end_weights, UNIVERSE).mean(),
            "equal_weight": group_weights(ew_month_end, UNIVERSE).mean(),
        }
    )
    sector_tilts["average_active_weight"] = sector_tilts["momentum"] - sector_tilts["equal_weight"]
    latest_holdings, latest_sector_risk = latest_risk_view(momentum, asset_returns)

    return Study(
        quality=quality,
        momentum=momentum,
        equal_weight=equal_weight,
        returns=returns,
        performance=performance,
        relative=relative,
        costs=pd.DataFrame(cost_rows),
        breakeven_bps=breakeven_cost_bps(momentum, equal_weight),
        periods=period_table(returns, PERIODS, MOMENTUM, EQUAL_WEIGHT),
        calendar=calendar_year_returns(returns),
        worst_window=worst_active_window(returns[MOMENTUM], returns[EQUAL_WEIGHT], months=3),
        robustness=robustness_grid(stock_prices, asset_returns, signal_dates, eligible, start, returns[EQUAL_WEIGHT]),
        betas=rolling_beta(returns[[MOMENTUM, EQUAL_WEIGHT]], spy),
        sector_tilts=sector_tilts.sort_values("average_active_weight"),
        latest_holdings=latest_holdings,
        latest_sector_risk=latest_sector_risk,
    )


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def save_tables(study: Study) -> None:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    study.performance.to_csv(OUTPUTS / "performance.csv", index_label="series")
    study.relative.to_csv(OUTPUTS / "relative_performance.csv", index_label="comparison")
    study.costs.to_csv(OUTPUTS / "cost_sensitivity.csv", index=False)
    study.periods.to_csv(OUTPUTS / "subperiods.csv", index=False)
    study.calendar.to_csv(OUTPUTS / "calendar_year_returns.csv")
    study.robustness.to_csv(OUTPUTS / "robustness_grid.csv", index=False)
    study.sector_tilts.to_csv(OUTPUTS / "sector_tilts.csv", index_label="sector")
    study.latest_holdings.to_csv(OUTPUTS / "latest_holdings_risk.csv", index_label="ticker")
    study.momentum.trades.to_csv(OUTPUTS / "momentum_trades.csv", index=False)
    study.quality.to_csv(OUTPUTS / "data_quality.csv", index=False)
    monthly_returns(study.returns).to_csv(OUTPUTS / "monthly_returns.csv", index_label="month")

    metadata = {
        "headline_spec": asdict(HEADLINE),
        "cost_bps_per_unit_traded": COST_BPS,
        "execution_lag_days": EXECUTION_LAG,
        "min_history_months": MIN_HISTORY_MONTHS,
        "universe_size": len(UNIVERSE),
        "price_window": [PRICE_START, PRICE_END],
        "backtest_window": [study.returns.index.min().date().isoformat(), study.returns.index.max().date().isoformat()],
        "known_data_issues": {ticker: {"history_from": d, "reason": r} for ticker, (d, r) in KNOWN_DATA_ISSUES.items()},
        "price_cache_sha256": file_digest(PRICE_CACHE),
        "rate_cache_sha256": file_digest(RATE_CACHE),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    (OUTPUTS / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def save_figures(study: Study) -> None:
    window = study.worst_window
    plot_backtest_growth(study.returns, FIGURES / "growth.png")
    plot_backtest_drawdowns(study.returns, FIGURES / "drawdowns.png")
    plot_calendar_active_returns(study.calendar[MOMENTUM] - study.calendar[EQUAL_WEIGHT], FIGURES / "calendar_active_returns.png")
    plot_cost_sensitivity(study.costs, study.breakeven_bps, COST_BPS, FIGURES / "cost_sensitivity.png")
    plot_rolling_beta(study.betas, FIGURES / "rolling_beta.png", shade=(window["start_month"], window["end_month"]))
    plot_robustness_grid(study.robustness, FIGURES / "robustness_grid.png")
    plot_sector_tilts(study.sector_tilts["average_active_weight"], FIGURES / "sector_tilts.png")


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def pp(value: float, digits: int = 1) -> str:
    return f"{value * 100:+.{digits}f} pp"


def holdings_by_sector_before(result: BacktestResult, month: str) -> pd.Series:
    """Sector mix of the book held going into the given month."""
    trades = result.trades["trade_date"]
    trade_date = trades[trades < pd.Timestamp(f"{month}-01")].iloc[-1]
    weights = result.weights.loc[[trade_date]]
    return group_weights(weights, UNIVERSE).iloc[0].sort_values(ascending=False)


def summary_markdown(study: Study) -> str:
    net = study.performance[study.performance["costs"] != "gross"]
    rows = {
        "CAGR": net["cagr"].map(pct),
        "Volatility": net["volatility"].map(pct),
        "Sharpe (vs T-bills)": net["sharpe"].map("{:.2f}".format),
        "Max drawdown": net["max_drawdown"].map(pct),
        "Beta to SPY": net["beta_vs_spy"].map("{:.2f}".format),
        "One-way turnover per year": net["annual_turnover"].map(lambda x: "n/a" if pd.isna(x) else f"{x:.0%}"),
    }
    return pd.DataFrame(rows).T.to_markdown()


def relative_markdown(study: Study) -> str:
    table = study.relative.copy()
    display = pd.DataFrame(
        {
            "CAGR difference": table["cagr_difference"].map(pp),
            "Tracking error": table["tracking_error"].map(pct),
            "Information ratio": table["information_ratio"].map("{:.2f}".format),
            "Months ahead": table["monthly_hit_rate"].map(lambda x: f"{x:.0%}"),
            "t-stat (Newey-West)": table["nw_tstat"].map("{:.2f}".format),
            "95% bootstrap interval": [f"{pp(lo)} to {pp(hi)}" for lo, hi in zip(table["bootstrap_ci_low"], table["bootstrap_ci_high"], strict=True)],
        },
        index=table.index,
    )
    return display.to_markdown()


def significance(t_stat: float) -> str:
    return "statistically significant at the 5% level" if abs(t_stat) >= 1.96 else "not statistically significant at the 5% level"


def build_report(study: Study) -> str:
    perf = study.performance
    net = perf[perf["costs"] != "gross"]
    gross = perf[perf["costs"] == "gross"]
    mom_ew = study.relative.loc["Momentum vs equal weight"]
    ew_spy = study.relative.loc["Equal weight vs SPY"]
    trades = study.momentum.trades.iloc[1:]
    window = study.worst_window
    crash_book = holdings_by_sector_before(study.momentum, window["start_month"])
    crash_beta = study.betas.loc[: f"{window['start_month']}-01"].iloc[-1]
    grid = study.robustness
    by_size = grid.groupby("top_n")["active_cagr_vs_equal_weight"].mean()
    latest = study.latest_holdings
    sector_risk = study.latest_sector_risk
    top_sector = sector_risk.index[0]
    first_day, last_day = study.returns.index.min().date(), study.returns.index.max().date()
    years = len(study.returns) / 252
    flagged = study.quality[study.quality["flagged_for_review"]]

    periods = study.periods.copy()
    periods_md = pd.DataFrame(
        {
            "Period": periods["period"],
            "Momentum": periods[f"{MOMENTUM}_return"].map(pct),
            "Equal weight": periods[f"{EQUAL_WEIGHT}_return"].map(pct),
            "SPY": periods[f"{SPY}_return"].map(pct),
            "Momentum minus equal weight (annualised)": periods["active_cagr"].map(pp),
        }
    ).to_markdown(index=False)

    cost_md = pd.DataFrame(
        {
            "Cost (bps per unit traded)": study.costs["cost_bps"],
            "Momentum CAGR": study.costs["momentum_cagr"].map(pct),
            "Equal-weight CAGR": study.costs["equal_weight_cagr"].map(pct),
            "Difference": study.costs["active_cagr"].map(pp),
        }
    ).to_markdown(index=False)

    flagged_md = flagged[["ticker", "largest_move_date", "largest_daily_move"]].assign(
        largest_daily_move=lambda f: f["largest_daily_move"].map(pct)
    ).to_markdown(index=False)

    return f"""# Cross-Sectional Momentum Backtest

An extension of the [portfolio risk analysis](README.md). The question here is narrower and harder: **does ranking large-cap US stocks on past returns and holding the strongest add value over simply holding all of them, once trading costs are paid?**

## Result

Over {first_day} to {last_day} ({years:.1f} years), the momentum portfolio compounded at {pct(net.loc[MOMENTUM, 'cagr'])} a year after costs, against {pct(net.loc[EQUAL_WEIGHT, 'cagr'])} for an equal-weight portfolio of the same stocks and {pct(net.loc[SPY, 'cagr'])} for SPY.

{summary_markdown(study)}

The comparison that matters is momentum against equal weight, because both draw on the same stocks on the same dates and pay the same costs. On that comparison the edge is {pp(mom_ew['cagr_difference'])} a year, with a t-statistic of {mom_ew['nw_tstat']:.2f}: {significance(mom_ew['nw_tstat'])}. A block bootstrap puts the 95% interval for the annual difference at {pp(mom_ew['bootstrap_ci_low'])} to {pp(mom_ew['bootstrap_ci_high'])}. The strategy also took more risk: volatility of {pct(net.loc[MOMENTUM, 'volatility'])} against {pct(net.loc[EQUAL_WEIGHT, 'volatility'])}, which leaves the Sharpe ratios close ({net.loc[MOMENTUM, 'sharpe']:.2f} against {net.loc[EQUAL_WEIGHT, 'sharpe']:.2f}).

The large gap to SPY ({pp(study.relative.loc['Momentum vs SPY', 'cagr_difference'])} a year) should not be read as skill. Most of it is already present in the passive equal-weight portfolio ({pp(ew_spy['cagr_difference'])} a year over SPY), which reflects how the universe was chosen rather than anything the signal did. See [Survivorship bias](#survivorship-bias).

**Conclusion:** the signal points in the expected direction and survives realistic costs, but {years:.0f} years of data on {len(UNIVERSE)} stocks cannot distinguish a {pp(mom_ew['cagr_difference'])} edge from luck, and the edge disappears if trading costs exceed about {study.breakeven_bps:.0f} bps per unit traded.

![Growth of $1](outputs/backtest/figures/growth.png)

## Strategy

| Choice | Specification | Reason |
|:--|:--|:--|
| Universe | {len(UNIVERSE)} current large-cap US stocks (approximately the S&P 100) | Liquid enough that a 10 bps cost assumption is defensible |
| Eligibility | Trading on the signal date with at least {MIN_HISTORY_MONTHS} months of price history | Same rule for the strategy and the benchmark |
| Signal | Return from month t-12 to month t-1 (12-1 momentum) | Standard academic definition; the most recent month is skipped because short-term returns tend to reverse |
| Portfolio | Top {HEADLINE.top_n} stocks by signal, equally weighted | Fixed before running the backtest |
| Rebalance | Monthly; signal at the last close of the month | |
| Execution | At the close {EXECUTION_LAG} trading day after the signal | The portfolio cannot trade on a price it has just used to decide |
| Costs | {COST_BPS:g} bps on every unit of notional traded, both buys and sells | Commission, spread and impact for mega-cap names; sensitivity tested below |
| Primary benchmark | Equal weight across the eligible universe, rebalanced monthly with the same costs | Isolates the effect of the signal from the effect of the universe |
| Secondary benchmark | SPY (total return) | Shows what an investor could have bought instead |
| Risk-free rate | 13-week T-bill yield, daily | Rates ranged from zero to above 5% over the period, so a constant would distort Sharpe ratios |

## Is The Edge Real?

{relative_markdown(study)}

Inference uses monthly active returns. The t-statistic uses Newey-West standard errors with three lags, because active returns are serially correlated: holdings carry over from month to month. The bootstrap resamples six-month blocks of paired monthly returns, which preserves that dependence and volatility clustering. Both point the same way: the strategy beat equal weight in {mom_ew['monthly_hit_rate']:.0%} of months, and the average difference was positive in {mom_ew['bootstrap_prob_positive']:.0%} of bootstrap samples. That is suggestive but well short of the evidence needed to commit capital.

The tracking error against equal weight is {pct(mom_ew['tracking_error'])}, so an investor would have endured large swings around the benchmark for a small average gain. The information ratio of {mom_ew['information_ratio']:.2f} summarises that trade-off.

## Trading Costs

The strategy replaced an average of {trades['names_added'].mean():.1f} of its {HEADLINE.top_n} holdings each month, a one-way turnover of {net.loc[MOMENTUM, 'annual_turnover']:.0%} a year compared with {net.loc[EQUAL_WEIGHT, 'annual_turnover']:.0%} for equal weight. At the base-case cost this reduced the strategy's return by {(gross.loc[MOMENTUM, 'cagr'] - net.loc[MOMENTUM, 'cagr']) * 100:.1f} pp a year.

{cost_md}

![Cost sensitivity](outputs/backtest/figures/cost_sensitivity.png)

The break-even cost of {study.breakeven_bps:.0f} bps is comfortably above realistic costs for the largest US stocks, so costs alone do not eliminate the edge here. In a smaller-cap universe, where spreads and market impact are larger, they would.

## When It Works And When It Fails

{periods_md}

![Calendar-year active return](outputs/backtest/figures/calendar_active_returns.png)

The worst three-month stretch against equal weight was {window['start_month']} to {window['end_month']}, when momentum lagged by {abs(window['active_return']) * 100:.1f} percentage points. This is the well-documented momentum crash. After a year of falling markets, the stocks with the best trailing returns were defensive: going into that period the portfolio held {pct(crash_book.iloc[0], 0)} in {crash_book.index[0]}, {pct(crash_book.iloc[1], 0)} in {crash_book.index[1]} and {pct(crash_book.iloc[2], 0)} in {crash_book.index[2]}. Its six-month beta was {crash_beta[MOMENTUM]:.2f} against {crash_beta[EQUAL_WEIGHT]:.2f} for equal weight. When the market rebounded sharply from its March 2009 low, the recovery was led by the beaten-down financials and cyclicals the portfolio did not own.

![Rolling beta](outputs/backtest/figures/rolling_beta.png)

The rolling beta shows this is a recurring feature rather than a one-off. Momentum's market exposure is not a fixed property of the strategy: it inherits the beta of whatever has recently performed well, and the middle 90% of its six-month beta readings spans {study.betas[MOMENTUM].quantile(0.05):.2f} to {study.betas[MOMENTUM].quantile(0.95):.2f}, against {study.betas[EQUAL_WEIGHT].quantile(0.05):.2f} to {study.betas[EQUAL_WEIGHT].quantile(0.95):.2f} for equal weight. That makes it vulnerable at sharp turning points. The fall in equal weight's beta during 2026 reflects SPY's concentration: a handful of mega-caps drove most of the index's daily moves, which an equal-weight portfolio does not share.

## What The Strategy Is Exposed To

![Sector tilts](outputs/backtest/figures/sector_tilts.png)

On average the strategy was overweight Information Technology by {study.sector_tilts.loc['Information Technology', 'average_active_weight'] * 100:.1f} pp and underweight Consumer Staples by {abs(study.sector_tilts.loc['Consumer Staples', 'average_active_weight']) * 100:.1f} pp. Part of its return over this period is therefore a bet on the technology sector, which happened to lead the market for most of the sample. Without a sector-neutral version, this backtest cannot separate stock selection from sector rotation.

Applying the [risk contribution method](README.md#portfolio-risk--diversification) from the main analysis to the current {HEADLINE.top_n} holdings, using the trailing year of returns: {top_sector} accounts for {pct(sector_risk.loc[top_sector, 'weight'], 0)} of capital but {pct(sector_risk.loc[top_sector, 'risk_contribution_pct'], 0)} of estimated volatility, and the three largest risk contributors ({', '.join(latest.index[:3])}) account for {pct(latest['risk_contribution_pct'].iloc[:3].sum(), 0)}. An equally weighted portfolio does not have equal risk, the same finding as in the main analysis.

## Robustness

The headline specification was fixed before running the backtest. The grid below varies the lookback and the number of holdings to check that the result does not depend on that one choice. It was not used to pick the best variant.

![Robustness grid](outputs/backtest/figures/robustness_grid.png)

{int((grid['active_cagr_vs_equal_weight'] > 0).sum())} of {len(grid)} variants beat equal weight after costs. The more consistent pattern is across columns: averaged over lookbacks, the edge is {pp(by_size.iloc[0])} with {by_size.index[0]} holdings, {pp(by_size.iloc[1])} with {by_size.index[1]} and {pp(by_size.iloc[2])} with {by_size.index[2]}. That is what a genuine ranking signal should produce: the further down the ranking the portfolio reaches, the more it resembles the benchmark. Concentration also raises volatility and stock-specific risk, so the top-10 results lean heavily on a few names and are less reliable than the averages suggest.

## Bias Controls

### Look-ahead bias
Signals use only closing prices up to and including the signal date, and trades fill one trading day later. Tests in `tests/test_backtest.py` check this directly: changing every price after a given date leaves all earlier portfolio decisions unchanged, and a price jump on the execution day is not earned by the incoming position.

### Survivorship bias
The universe is today's largest companies, so it excludes every stock that was large in 2005 and later collapsed, merged or shrank out of the index. This inflates the returns of any long-only portfolio drawn from it. The {pp(ew_spy['cagr_difference'])} a year by which the passive equal-weight portfolio beat SPY gives a sense of the scale, although equal weighting itself also contributes to that gap.

The effect on the momentum comparison is less clear. Companies that failed usually fell for months beforehand, so momentum would have sold them while equal weight kept holding them; including them would probably help momentum relative to the benchmark. On the other hand, the universe contains companies that are large today because they rose steadily for years, which is exactly what momentum buys. Without point-in-time constituent data (for example from CRSP or Compustat) the net direction cannot be determined, which is a further reason not to rely on the measured edge.

### Data quality
Adjusted prices come from Yahoo Finance via `yfinance`. Every daily move larger than 50% is listed in `outputs/backtest/data_quality.csv` and was checked against known events:

{flagged_md}

Each falls on a date with a known cause (AIG and Citigroup during the 2008-09 government rescues and the March 2009 rally, Morgan Stanley when Mitsubishi UFJ's investment closed in October 2008, AMD after its April 2016 results), so they are kept. The screen also caught a vendor error: Danaher's July 2016 Fortive spin-off was applied as both a share split and a cash dividend, producing a false 61% one-day gain. Danaher's history before that date is discarded, so it becomes eligible again a year later. Bank of New York Mellon is listed under its current ticker BNY.

### Overfitting
One specification, chosen in advance from the academic literature. There is no train/test split because nothing was fitted. Splitting a fixed rule into two periods would only reduce the sample available for testing it. The subperiod table above serves the same purpose of checking stability over time.

## Limitations

- Survivorship bias, as described above, is the largest limitation and inflates absolute returns.
- One trading cost assumption for all stocks and dates. Real costs were higher in 2008 and are higher for larger trades.
- Taxes, short-sale constraints and dividend timing are ignored. Dividends are included through adjusted prices.
- The strategy is long-only, so it combines the momentum effect with full market exposure. Academic momentum factors are long-short.
- No sector or beta neutralisation, so the result mixes stock selection with sector and market timing.
- 2026 covers January to November.

## Reproducing

```bash
python scripts/run_backtest.py   # downloads prices on first run, then uses the cache in data/
pytest
```

The run writes all tables to `outputs/backtest/`, figures to `outputs/backtest/figures/`, and this report. `outputs/backtest/run_metadata.json` records the configuration, the data window, a hash of the cached price files and the package versions, so a later run can be checked against this one.

| Module | Responsibility |
|:--|:--|
| `src/universe.py` | Universe, sectors, date window and known data issues |
| `src/data.py` | Download, caching and cleaning of a price panel with staggered listings |
| `src/signals.py` | Rebalance dates, momentum scores, eligibility and target weights |
| `src/backtest.py` | Daily simulation with execution lag, weight drift and trading costs |
| `src/evaluation.py` | Performance statistics, Newey-West t-statistics, block bootstrap and break-even cost |
| `scripts/run_backtest.py` | End-to-end pipeline: data, backtests, tables, figures and this report |
"""


def main() -> None:
    study = build_study()
    save_tables(study)
    save_figures(study)
    (ROOT / "BACKTEST.md").write_text(build_report(study))
    print("Backtest complete.")
    with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
        print(study.performance)
        print(study.relative)
        print(f"Break-even cost: {study.breakeven_bps:.1f} bps")


if __name__ == "__main__":
    main()
