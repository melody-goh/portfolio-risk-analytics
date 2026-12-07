from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))

import numpy as np
import pandas as pd

from portfolio_analytics.data import clean_price_data, data_quality_summary, download_adjusted_prices, returns_from_prices
from portfolio_analytics.formatting import num, pct, pp, pp_short
from portfolio_analytics.metrics import (
    cumulative_returns,
    drawdown,
    ending_weights,
    performance_summary,
    portfolio_returns,
    return_contribution,
    risk_contribution,
    rolling_return,
    scenario_returns,
)
from portfolio_analytics.portfolio import (
    ANALYSIS_END_DATE,
    BENCHMARK,
    HOLDINGS,
    RISK_FREE_RATE,
    START_DATE,
    TRADING_DAYS,
    equal_weights,
    hhi,
    portfolio_table,
)
from portfolio_analytics.visualisation import (
    plot_allocation,
    plot_correlation,
    plot_cumulative_performance,
    plot_drawdowns,
    plot_exposure_summary,
    plot_return_contribution,
    plot_risk_contribution,
    plot_rolling_active_return,
    plot_stress_scenarios,
)

OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"


def metrics_total_return(summary: pd.DataFrame) -> float:
    return float(summary.set_index("metric").loc["total_return", "value"])


def drawdown_period_summary(series: pd.Series, label: str) -> dict[str, object]:
    wealth = (1 + series).cumprod()
    running_peak = wealth.cummax()
    dd = wealth / running_peak - 1
    trough = dd.idxmin()
    peak = wealth.loc[:trough].idxmax()
    recovery_candidates = wealth.loc[trough:][wealth.loc[trough:] >= wealth.loc[peak]]
    recovery = recovery_candidates.index[0] if not recovery_candidates.empty else pd.NaT
    recovery_days = (recovery - trough).days if pd.notna(recovery) else np.nan
    return {
        "series": label,
        "peak_date": peak.date().isoformat(),
        "trough_date": trough.date().isoformat(),
        "recovery_date": recovery.date().isoformat() if pd.notna(recovery) else "not recovered by period end",
        "max_drawdown": float(dd.loc[trough]),
        "calendar_days_to_recovery": recovery_days,
    }


def exposure_summary(
    holdings: pd.DataFrame,
    return_contrib: pd.DataFrame,
    risk_contrib: pd.DataFrame,
    total_return: float,
) -> pd.DataFrame:
    data = holdings.drop(columns=["weight"]).set_index("ticker").join(
        return_contrib[["weight", "holding_total_return", "return_contribution"]]
    ).join(risk_contrib[["risk_contribution_pct"]])
    data["ending_weight"] = data["weight"] * (1 + data["holding_total_return"]) / (1 + total_return)
    grouped = data.groupby("cluster").agg(
        starting_weight=("weight", "sum"),
        ending_weight=("ending_weight", "sum"),
        return_contribution=("return_contribution", "sum"),
        risk_contribution_pct=("risk_contribution_pct", "sum"),
    )
    grouped["return_contribution_share"] = grouped["return_contribution"] / total_return
    return grouped.sort_values("risk_contribution_pct", ascending=False).reset_index()


def build_analysis() -> dict[str, pd.DataFrame]:
    tickers = list(HOLDINGS) + [BENCHMARK]
    raw_prices = download_adjusted_prices(tickers, START_DATE, cache_path=ROOT / "data" / "adjusted_prices.csv")
    analysis_raw_prices = raw_prices.loc[:ANALYSIS_END_DATE]
    prices = clean_price_data(analysis_raw_prices, BENCHMARK, expected_tickers=tickers)
    returns = returns_from_prices(prices)

    weights = equal_weights()
    asset_returns = returns[weights.index]
    benchmark_returns = returns[BENCHMARK].rename("SPY")
    port_returns = portfolio_returns(asset_returns, weights)
    final_weights = ending_weights(asset_returns, weights)

    cumulative = pd.concat(
        [cumulative_returns(port_returns), cumulative_returns(benchmark_returns)],
        axis=1,
    )
    cumulative.columns = ["Portfolio", "SPY"]

    drawdowns = pd.concat([drawdown(port_returns), drawdown(benchmark_returns)], axis=1)
    drawdowns.columns = ["Portfolio", "SPY"]
    dd_periods = pd.DataFrame(
        [
            drawdown_period_summary(port_returns, "Portfolio"),
            drawdown_period_summary(benchmark_returns, "SPY"),
        ]
    )
    dd_periods.to_csv(OUTPUTS / "drawdown_periods.csv", index=False)

    summary = performance_summary(port_returns, benchmark_returns, RISK_FREE_RATE, TRADING_DAYS)
    summary.to_csv(OUTPUTS / "summary_metrics.csv", index=False)

    allocation = portfolio_table()
    allocation = allocation.merge(final_weights.rename("ending_weight"), left_on="ticker", right_index=True)
    allocation["weight_change"] = allocation["ending_weight"] - allocation["weight"]
    allocation.to_csv(OUTPUTS / "portfolio_holdings.csv", index=False)

    ret_contrib = return_contribution(asset_returns, weights)
    ret_contrib.rename(
        columns={
            "weight": "starting_weight",
            "return_contribution": "contribution_to_cumulative_return",
        }
    ).to_csv(OUTPUTS / "return_contribution.csv")

    risk_contrib = risk_contribution(asset_returns, weights, TRADING_DAYS)
    risk_contrib.to_csv(OUTPUTS / "risk_contribution.csv")

    exposures = exposure_summary(allocation, ret_contrib, risk_contrib, metrics_total_return(summary))
    exposures.to_csv(OUTPUTS / "exposure_summary.csv", index=False)

    corr = asset_returns.corr()
    corr.to_csv(OUTPUTS / "correlation_matrix.csv")

    quality = data_quality_summary(analysis_raw_prices, prices, returns, tickers, BENCHMARK)
    quality.to_csv(OUTPUTS / "data_quality_summary.csv", index=False)

    rolling = pd.concat(
        [
            rolling_return(port_returns, 252),
            rolling_return(benchmark_returns, 252),
            rolling_return(port_returns, 252) - rolling_return(benchmark_returns, 252),
        ],
        axis=1,
    ).dropna()
    rolling.columns = ["Portfolio", "SPY", "Active"]
    rolling.to_csv(OUTPUTS / "rolling_12m_returns.csv")

    scenarios = {
        "2022 rate shock": ("2022-01-03", "2022-10-14"),
        "Regional banking stress": ("2023-03-08", "2023-03-24"),
        "2025 tariff sell-off": ("2025-04-02", "2025-04-08"),
    }
    scenario_summary, scenario_holdings = scenario_returns(asset_returns, benchmark_returns, weights, scenarios)
    scenario_summary.to_csv(OUTPUTS / "stress_scenarios.csv", index=False)
    scenario_holdings.rename(
        columns={"return_contribution": "contribution_to_scenario_return"}
    ).to_csv(OUTPUTS / "stress_scenario_holdings.csv", index=False)

    sanity_rows = [
        {"check": "weights_sum", "value": weights.sum(), "pass": bool(np.isclose(weights.sum(), 1.0))},
        {
            "check": "risk_contribution_pct_sum",
            "value": risk_contrib["risk_contribution_pct"].sum(),
            "pass": bool(np.isclose(risk_contrib["risk_contribution_pct"].sum(), 1.0)),
        },
        {
            "check": "cvar_95_ge_var_95",
            "value": float(summary.set_index("metric").loc["historical_cvar_95", "value"] - summary.set_index("metric").loc["historical_var_95", "value"]),
            "pass": bool(summary.set_index("metric").loc["historical_cvar_95", "value"] >= summary.set_index("metric").loc["historical_var_95", "value"]),
        },
        {
            "check": "cvar_99_ge_var_99",
            "value": float(summary.set_index("metric").loc["historical_cvar_99", "value"] - summary.set_index("metric").loc["historical_var_99", "value"]),
            "pass": bool(summary.set_index("metric").loc["historical_cvar_99", "value"] >= summary.set_index("metric").loc["historical_var_99", "value"]),
        },
        {
            "check": "return_contribution_reconciles",
            "value": float(ret_contrib["return_contribution"].sum() - metrics_total_return(summary)),
            "pass": bool(np.isclose(ret_contrib["return_contribution"].sum(), metrics_total_return(summary))),
        },
        {
            "check": "price_return_row_reconciliation",
            "value": len(prices) - len(returns),
            "pass": bool(len(prices) == len(returns) + 1),
        },
        {
            "check": "no_missing_prices_after_cleaning",
            "value": int(prices.isna().sum().sum()),
            "pass": bool(prices.notna().all().all()),
        },
    ]
    sanity = pd.DataFrame(sanity_rows)
    sanity.to_csv(OUTPUTS / "sanity_checks.csv", index=False)

    plot_cumulative_performance(cumulative, FIGURES / "cumulative_performance.png")
    plot_drawdowns(drawdowns, FIGURES / "drawdowns.png")
    plot_allocation(weights, FIGURES / "allocation.png", final_weights)
    plot_correlation(corr, FIGURES / "correlation_matrix.png")
    plot_return_contribution(ret_contrib, FIGURES / "return_contribution.png")
    plot_risk_contribution(risk_contrib, FIGURES / "risk_contribution.png")
    plot_exposure_summary(exposures, FIGURES / "exposure_summary.png")
    plot_rolling_active_return(rolling, FIGURES / "rolling_12m_returns.png")
    plot_stress_scenarios(scenario_summary, FIGURES / "stress_scenarios.png")

    return {
        "prices": prices,
        "returns": returns,
        "portfolio_returns": port_returns.to_frame(),
        "benchmark_returns": benchmark_returns.to_frame(),
        "summary": summary,
        "holdings": allocation,
        "ending_weights": final_weights.to_frame(),
        "return_contribution": ret_contrib,
        "risk_contribution": risk_contrib,
        "exposure_summary": exposures,
        "correlation": corr,
        "scenario_summary": scenario_summary,
        "scenario_holdings": scenario_holdings,
        "drawdown_periods": dd_periods,
        "quality": quality,
        "sanity": sanity,
    }


def backtest_highlights() -> list[str]:
    """Headline backtest findings for the README, if scripts/run_backtest.py has been run."""
    backtest = OUTPUTS / "backtest"
    names = ("relative_performance.csv", "factor_exposures.csv", "power.csv", "sector_relative_comparison.csv")
    relative_path, factors_path, power_path, sector_path = (backtest / name for name in names)
    if not all(path.exists() for path in (relative_path, factors_path, power_path, sector_path)):
        return []
    sector = pd.read_csv(sector_path, index_col="strategy")
    headline, sector_relative = sector.loc["Momentum"], sector.loc["Sector-relative momentum"]
    overweight = pd.read_csv(backtest / "sector_tilts.csv", index_col=0)["average_active_weight"].idxmax()
    total = headline["allocation_effect"] + headline["selection_effect"]
    sector_label = "Stock selection, not sector rotation" if abs(headline["allocation_effect"]) < 0.25 * abs(total) else "Sector attribution"
    verdict = "still short of significance" if abs(sector_relative["nw_tstat"]) < 1.96 else "significant only before allowing for the other variants tested"
    power = pd.read_csv(power_path, index_col="measure")["value"]
    relative = pd.read_csv(relative_path, index_col="comparison").loc["Momentum vs equal weight"]
    factors = pd.read_csv(factors_path).set_index(["series", "term"])
    umd = factors.loc[("Momentum minus equal weight", "UMD")]
    spread_alpha = factors.loc[("Momentum minus equal weight", "alpha")]
    ew_alpha = factors.loc[("Equal weight", "alpha")]
    return [
        f"- **Momentum backtest:** beat an equal-weight portfolio of the same stocks by {relative['cagr_difference'] * 100:.1f} pp a year after trading costs, but the edge is not statistically significant (Newey-West t = {relative['nw_tstat']:.2f}), and a power calculation shows the {power['sample_years']:.0f}-year sample could only have reliably detected an edge above about {power['minimum_detectable_edge'] * 100:.1f} pp a year. A four-factor regression confirms the strategy captures the standard momentum factor (loading {umd['coef']:.2f}, t = {umd['t_stat']:.1f}) and leaves no alpha beyond it ({spread_alpha['coef'] * 100:.1f}% a year, t = {spread_alpha['t_stat']:.2f}).",
        f"- **{sector_label}:** a Brinson-Fachler attribution splits the {total * 100:.1f} pp a year of active return before costs into {headline['allocation_effect'] * 100:+.1f} pp from sector allocation and {headline['selection_effect'] * 100:+.1f} pp from stock selection, despite a persistent {overweight} overweight. Ranking stocks against their own sector instead cut sector concentration by {1 - sector_relative['sector_deviation'] / headline['sector_deviation']:.0%} and raised the edge to {sector_relative['cagr_difference'] * 100:.1f} pp (t = {sector_relative['nw_tstat']:.2f}), {verdict}.",
        f"- **Survivorship bias, estimated:** an equal-weight portfolio of today's large caps shows {ew_alpha['coef'] * 100:.1f}% a year of alpha (t = {ew_alpha['t_stat']:.1f}) that standard factors do not explain when tested back to 2005, most likely the gain from knowing in hindsight which companies would grow largest.",
    ]


def build_readme(results: dict[str, pd.DataFrame]) -> None:
    metrics = results["summary"].set_index("metric")["value"]
    holdings = results["holdings"].copy()
    ret = results["return_contribution"]
    risk = results["risk_contribution"]
    exposures = results["exposure_summary"]
    corr = results["correlation"]
    scenarios = results["scenario_summary"]
    scenario_holdings = results["scenario_holdings"]
    dd_periods = results["drawdown_periods"]
    prices = results["prices"]

    top_return = ret.iloc[0]
    weakest_return = ret.iloc[-1]
    top_risk = risk.iloc[0]
    top3_risk = risk.head(3)["risk_contribution_pct"].sum()
    corr_pairs = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().sort_values(ascending=False)
    top_corr_pair = corr_pairs.index[0]
    top_corr = corr_pairs.iloc[0]
    worst_scenario = scenarios.sort_values("portfolio_return").iloc[0]
    growth = exposures[exposures["cluster"] == "Mega-cap growth"].iloc[0]
    biggest_increase = holdings.sort_values("weight_change", ascending=False).iloc[0]
    biggest_decrease = holdings.sort_values("weight_change").iloc[0]
    starting_hhi = hhi(holdings.set_index("ticker")["weight"])
    ending_hhi = hhi(holdings.set_index("ticker")["ending_weight"])

    holdings_md = holdings[["ticker", "name", "sector", "weight", "ending_weight", "weight_change", "exposure"]].copy()
    holdings_md["weight"] = holdings_md["weight"].map(lambda x: pct(x, 0))
    holdings_md["ending_weight"] = holdings_md["ending_weight"].map(lambda x: pct(x, 1))
    holdings_md["weight_change"] = holdings_md["weight_change"].map(lambda x: f"{x * 100:+.1f} pp")

    exposures_display = exposures.copy()
    for column in ["starting_weight", "ending_weight", "return_contribution_share", "risk_contribution_pct"]:
        exposures_display[column] = exposures_display[column].map(lambda x: pct(x))

    scenarios_display = scenarios.assign(
        portfolio_return=scenarios["portfolio_return"].map(lambda x: pct(x)),
        benchmark_return=scenarios["benchmark_return"].map(lambda x: pct(x)),
        relative_return=scenarios["relative_return"].map(lambda x: pp_short(x)),
    )[["scenario", "start", "end", "portfolio_return", "benchmark_return", "relative_return"]]
    stress_contributors = (
        scenario_holdings.sort_values(["scenario", "return_contribution"])
        .groupby("scenario")
        .head(2)
        .assign(contribution_to_scenario_return=lambda frame: frame["return_contribution"].map(lambda x: pp_short(x)))
    )[["scenario", "ticker", "contribution_to_scenario_return"]]
    scenario_interpretation = pd.DataFrame(
        [
            {
                "scenario": row.scenario,
                "interpretation": (
                    "Broad 2022 equity/rate-pressure window; losses were concentrated in growth holdings, while the portfolio fell less than SPY."
                    if row.scenario == "2022 rate shock"
                    else "Sector-specific financial stress case; JPM was weak, but offsets from other holdings kept the overall portfolio impact limited."
                    if row.scenario == "Regional banking stress"
                    else "Short broad equity sell-off; portfolio and SPY losses were similar, showing limited short-window protection."
                ),
            }
            for row in scenarios.itertuples()
        ]
    )
    highlights = [
        f"- **Risk concentration:** the 10 holdings started at equal weights, yet mega-cap growth names were {pct(growth['starting_weight'])} of capital and {pct(growth['risk_contribution_pct'])} of estimated volatility.",
        f"- **Downside:** in the {worst_scenario['scenario']} the portfolio returned {pct(worst_scenario['portfolio_return'])} against {pct(worst_scenario['benchmark_return'])} for SPY, with a beta of {num(metrics['beta_vs_spy'])}.",
        *backtest_highlights(),
        "- **Engineering:** an installable package with a command-line interface; tests cover look-ahead bias, trade timing, cost accounting and an offline end-to-end run of the full study; CI runs lint and tests on every push; dependencies are pinned and each run records content hashes of its input data.",
    ]
    project_summary = pd.DataFrame(
        [
            {"measure": "Analysis period", "result": f"{prices.index.min().date()} to {prices.index.max().date()}"},
            {"measure": "Portfolio total return", "result": pct(metrics["total_return"])},
            {"measure": "SPY total return", "result": pct(metrics["spy_total_return"])},
            {"measure": "Annualised return / volatility", "result": f"{pct(metrics['annualised_return'])} / {pct(metrics['annualised_volatility'])}"},
            {"measure": "Sharpe / Sortino", "result": f"{num(metrics['sharpe_ratio'])} / {num(metrics['sortino_ratio'])}"},
            {"measure": "Beta vs SPY", "result": num(metrics["beta_vs_spy"])},
            {"measure": "Max drawdown", "result": pct(metrics["max_drawdown"])},
            {"measure": "Largest volatility contributor", "result": f"{top_risk.name} ({pct(top_risk['risk_contribution_pct'])})"},
        ]
    )

    readme = f"""# Portfolio Risk & Performance Analytics

[![tests](https://github.com/melody-goh/portfolio-risk-analytics/actions/workflows/tests.yml/badge.svg)](https://github.com/melody-goh/portfolio-risk-analytics/actions/workflows/tests.yml)

Two connected analyses of US large-cap equities, built as a reproducible Python pipeline:

1. **Portfolio risk analysis** (this page): whether a 10-stock portfolio earned enough for the risk it took, where that risk came from, and how portfolio construction affected the result.
2. **[Momentum strategy backtest](BACKTEST.md)**: whether buying the stocks with the strongest past-year returns beats an equal-weight portfolio of the same 100 or so stocks after trading costs, from 2005 to 2026.

## Highlights

{chr(10).join(highlights)}

## Investment Question

Is this portfolio generating sufficient returns for the risks it takes, where are those risks coming from, and what does the analysis imply about its construction?

## Project Summary

{project_summary.to_markdown(index=False)}

## Portfolio

The portfolio is initialized at equal 10% weights and then held without periodic rebalancing. Weights therefore drift with realised performance. SPY is used as the broad US equity benchmark, and the analysis uses completed daily observations available through {prices.index.max().date()}.

{holdings_md.to_markdown(index=False)}

Starting HHI was {starting_hhi:.2f}; ending HHI was {ending_hhi:.2f}. This measures capital concentration only, not risk concentration.

## Key Findings

### 1. Benchmark-relative performance was strong, but sample-dependent.
The portfolio returned {pct(metrics['total_return'])} versus {pct(metrics['spy_total_return'])} for SPY, with beta of {num(metrics['beta_vs_spy'])}. Tracking error was {pct(metrics['tracking_error'])} and the information ratio was {num(metrics['information_ratio'])}, so realised excess return historically compensated positively for benchmark-relative risk; this should not be interpreted as evidence of persistent alpha.

### 2. Equal starting capital did not translate into equal risk allocation.
{top_risk.name} contributed {pct(top_risk['risk_contribution_pct'])} of estimated portfolio volatility despite a 10% starting weight, and the top three risk contributors accounted for {pct(top3_risk)}. Mega-cap growth holdings were {pct(growth['starting_weight'])} of starting capital but {pct(growth['risk_contribution_pct'])} of estimated volatility, showing how common exposures can remain hidden behind sector labels.

### 3. Buy-and-hold allocation drift materially changed the portfolio.
Without rebalancing, {biggest_increase['ticker']} rose from 10.0% to {pct(biggest_increase['ending_weight'])} of portfolio value, while {biggest_decrease['ticker']} fell from 10.0% to {pct(biggest_decrease['ending_weight'])}. The implication is not that drift is inherently good or bad, but that an initially equal allocation does not stay equal unless rebalancing is part of the process.

### 4. Downside behaviour was uneven across stress windows.
The portfolio's maximum drawdown was {pct(metrics['max_drawdown'])}, compared with SPY's {pct(dd_periods.loc[dd_periods['series'] == 'SPY', 'max_drawdown'].iloc[0])}. In the weakest selected stress window ({worst_scenario['scenario']}), the portfolio returned {pct(worst_scenario['portfolio_return'])} versus {pct(worst_scenario['benchmark_return'])} for SPY, while the regional banking stress case showed JPM-specific weakness partly offset by other holdings.

## Performance Vs Benchmark

![Portfolio vs SPY cumulative performance](outputs/figures/cumulative_performance.png)

The portfolio's realised excess total return versus SPY was {pp(metrics['excess_total_return_vs_spy'])}. Its Sharpe ratio was {num(metrics['sharpe_ratio'])} and Sortino ratio was {num(metrics['sortino_ratio'])}, using a {pct(RISK_FREE_RATE, 0)} annual risk-free-rate assumption.

![Rolling 12-month returns](outputs/figures/rolling_12m_returns.png)

## Portfolio Risk & Diversification

![Portfolio allocation](outputs/figures/allocation.png)

![Correlation matrix](outputs/figures/correlation_matrix.png)

The highest pairwise daily-return correlation was {top_corr_pair[0]} / {top_corr_pair[1]} at {num(top_corr)}. This supports the core diversification question: number of holdings and sector variety do not necessarily produce differentiated risk exposure.

![Risk contribution](outputs/figures/risk_contribution.png)

Risk contribution is estimated from the annualised covariance matrix. Each holding's component contribution equals its portfolio weight multiplied by its marginal contribution to portfolio volatility, and the components reconcile to total portfolio volatility.

![Exposure summary](outputs/figures/exposure_summary.png)

| cluster | starting_weight | ending_weight | return_contribution_share | risk_contribution_pct |
|:--|--:|--:|--:|--:|
{chr(10).join(f"| {row.cluster} | {row.starting_weight} | {row.ending_weight} | {row.return_contribution_share} | {row.risk_contribution_pct} |" for row in exposures_display.itertuples())}

## Return Contribution

![Return contribution](outputs/figures/return_contribution.png)

{top_return.name} contributed approximately {pp(top_return['return_contribution'])} to the portfolio's cumulative return, while {weakest_return.name} contributed approximately {pp(weakest_return['return_contribution'])}. This is different from holding return and different from portfolio weight.

## Downside & Stress Behaviour

![Portfolio vs SPY drawdown](outputs/figures/drawdowns.png)

Historical daily VaR was {pct(metrics['historical_var_95'])} at 95% confidence and {pct(metrics['historical_var_99'])} at 99% confidence. CVaR / Expected Shortfall was {pct(metrics['historical_cvar_95'])} at 95% and {pct(metrics['historical_cvar_99'])} at 99%, describing the average loss on days beyond the VaR threshold.

{dd_periods.assign(max_drawdown=dd_periods['max_drawdown'].map(lambda x: pct(x)))[['series', 'peak_date', 'trough_date', 'recovery_date', 'max_drawdown', 'calendar_days_to_recovery']].to_markdown(index=False)}

![Stress scenarios](outputs/figures/stress_scenarios.png)

{scenarios_display.to_markdown(index=False)}

{scenario_interpretation.to_markdown(index=False)}

Largest negative holding contributors by scenario:

{stress_contributors.to_markdown(index=False)}

## Portfolio Implications

- A future portfolio review should distinguish strategic allocation from drifted allocation; buy-and-hold winners can become larger exposures without an explicit allocation decision.
- Mega-cap growth exposure deserves separate monitoring because it represented a larger share of estimated volatility than starting capital.
- Benchmark-relative success should be assessed against tracking error and information ratio, not only cumulative outperformance.
- Stress results suggest value in examining which holdings offset sector-specific shocks and which names dominate short-window losses.

This is analytical interpretation, not personalised investment advice.

## Momentum Strategy Backtest

[BACKTEST.md](BACKTEST.md) moves from evaluating one portfolio to testing an investment rule: a monthly-rebalanced 12-1 momentum strategy across about 100 large-cap US stocks from 2005, net of trading costs, measured against an equal-weight portfolio of the same stocks. It covers look-ahead and survivorship bias, statistical significance, cost sensitivity, the strategy's sector and beta exposures, a sector attribution with a sector-relative variant, and applies the risk-contribution method above to the strategy's holdings.

## Methodology & Assumptions

- Data source: adjusted close prices from `yfinance`, cached locally when the pipeline runs.
- Input validation: the pipeline checks duplicate tickers, date ordering, required columns, benchmark availability and post-cleaning data completeness before calculating returns.
- Analysis period: {prices.index.min().date()} to {prices.index.max().date()}. The end date is fixed to avoid including potentially incomplete later observations from the local cache.
- Return frequency: daily simple returns.
- Annualisation: 252 trading days.
- Risk-free rate: {pct(RISK_FREE_RATE, 0)} annual, used for Sharpe and Sortino. Here the Sharpe ratio compares compound annual return with that constant rate, which suits a single buy-and-hold portfolio; the momentum backtest uses daily returns in excess of actual T-bill rates, the usual convention when comparing strategies over a period when rates moved from zero to 5%.
- Portfolio construction: initialized at 10% per holding, then held without periodic rebalancing.
- Benchmark: SPY, aligned to the same trading dates.
- VaR/CVaR: historical daily return distribution, reported as positive losses.
- Dividends and corporate actions: handled through adjusted prices.
- Risk contribution: covariance-based marginal and component contribution to annualised volatility using the starting 10% allocation as the strategic risk exposure.

## Limitations

- The portfolio is illustrative and hand selected; results should not be read as proof of superior security selection.
- Historical return, volatility and covariance estimates are sample-dependent and may not persist.
- SPY is a useful broad benchmark, but it is not a perfect benchmark for a concentrated 10-stock portfolio.
- Historical stress windows show observed behaviour during specific episodes, not all possible future states.
- The analysis does not model transaction costs, taxes, intraday liquidity, currency effects or investor-specific constraints.

## Potential Extensions

The highest-value next extension would compare this buy-and-hold portfolio with a periodically rebalanced equal-weight version to test how rebalancing affects concentration, return, volatility, drawdown and risk contribution.

## Repository Structure

```text
src/portfolio_analytics/ Installable package: data, metrics, signals, backtest engine, evaluation, study, report and CLI
tests/                   Unit tests for calculations and backtest mechanics, plus an offline end-to-end study test
scripts/run_analysis.py  Pipeline for this analysis and README
scripts/run_backtest.py  Pipeline for the momentum backtest and BACKTEST.md (same as the momentum-backtest command)
outputs/                 Generated figures and summary tables
outputs/backtest/        Momentum backtest tables, figures and run metadata
notebooks/               Executed analytical notebooks
data/                    Local data cache, excluded from Git
```

The generated `outputs/data_quality_summary.csv` records column coverage, missing values before cleaning, forward-filled values, dropped rows and date-alignment checks.

## Reproducing The Analysis

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
python scripts/run_backtest.py
python scripts/run_analysis.py
python scripts/execute_notebooks.py
pytest
```
"""
    (ROOT / "README.md").write_text(readme)


def build_interview_notes(results: dict[str, pd.DataFrame]) -> None:
    metrics = results["summary"].set_index("metric")["value"]
    risk = results["risk_contribution"]
    ret = results["return_contribution"]
    scenarios = results["scenario_summary"]
    corr = results["correlation"]
    top_corr = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool)).stack().sort_values(ascending=False)

    sections = {
        "annualised return": ("Compound yearly growth implied by the daily wealth path.", f"Portfolio annualised return was {pct(metrics['annualised_return'])}, versus a total-period return of {pct(metrics['total_return'])}.", "It summarises multi-year growth in a comparable annual unit, but it does not show volatility or drawdown.", "Why not just report total return?", "Because total return depends on sample length; annualised return is comparable, but still needs risk context."),
        "volatility": ("Annualised dispersion of daily returns.", f"Portfolio volatility was {pct(metrics['annualised_volatility'])}.", "It is the denominator for several risk-adjusted measures and helps compare return earned per unit of variation.", "Is volatility the same as risk?", "No. It is one risk proxy; drawdown and tail losses capture other investor experiences."),
        "Sharpe ratio": ("Excess annualised return divided by annualised volatility.", f"Sharpe was {num(metrics['sharpe_ratio'])} using a {pct(RISK_FREE_RATE, 0)} risk-free-rate assumption.", "It asks whether realised return compensated for total volatility.", "What would change if the risk-free rate changed?", "The numerator changes, so the Sharpe would move even if the portfolio return path did not."),
        "Sortino ratio": ("Excess annualised return divided by downside deviation below the daily risk-free target.", f"Sortino was {num(metrics['sortino_ratio'])}.", "It focuses more directly on harmful volatility than Sharpe.", "Why is Sortino different from Sharpe?", "It penalises only downside deviations, while Sharpe treats upside and downside variation symmetrically."),
        "beta": ("Sensitivity of portfolio returns to SPY returns.", f"Beta was {num(metrics['beta_vs_spy'])}.", "It shows broad-market exposure behind the portfolio's return path.", "Does beta below 1 mean the portfolio is low risk?", "Not necessarily; it means lower market sensitivity versus SPY, but idiosyncratic and concentration risks can remain."),
        "VaR": ("A historical daily loss threshold at a chosen confidence level.", f"Daily VaR was {pct(metrics['historical_var_95'])} at 95% and {pct(metrics['historical_var_99'])} at 99%.", "It gives a compact view of normal-tail loss magnitude under the historical sample.", "What is VaR's main weakness?", "It does not describe how bad losses are once the threshold is breached."),
        "CVaR / Expected Shortfall": ("Average historical loss beyond the VaR cutoff.", f"CVaR was {pct(metrics['historical_cvar_95'])} at 95% and {pct(metrics['historical_cvar_99'])} at 99%.", "It directly addresses tail severity.", "Why include CVaR if VaR is already shown?", "Because two portfolios can have the same VaR but very different average losses beyond VaR."),
        "maximum drawdown": ("Worst peak-to-trough decline in the cumulative wealth path.", f"Portfolio max drawdown was {pct(metrics['max_drawdown'])}.", "It shows the lived downside path, including when losses happened and whether recovery followed.", "Why can drawdown matter more than volatility?", "Investors experience sequences of losses, not just statistical dispersion."),
        "tracking error": ("Annualised volatility of portfolio returns minus SPY returns.", f"Tracking error was {pct(metrics['tracking_error'])}.", "It measures how much active risk the portfolio took versus the benchmark.", "Why is tracking error useful here?", "Because the project asks whether excess return was sufficient relative to benchmark-relative risk."),
        "information ratio": ("Annualised average active return divided by tracking error.", f"Information ratio was {num(metrics['information_ratio'])}.", "It tests whether active return compensated for active risk.", "Why not use Sharpe alone?", "Sharpe is absolute risk-adjusted return; information ratio is benchmark-relative skill or efficiency."),
        "correlation": ("Pairwise co-movement of daily holding returns.", f"Highest pair was {top_corr.index[0][0]} / {top_corr.index[0][1]} at {num(top_corr.iloc[0])}.", "It checks whether sector variety translated into differentiated return behaviour.", "Can sector diversification fail?", "Yes. Holdings in different sectors can still load on shared factors such as growth, rates or broad equity risk."),
        "diversification": ("The difference between holding count, capital weights, sectors, correlations and risk contribution.", "The portfolio had 10 equal starting weights, but the top three risk contributors accounted for 43.4% of volatility.", "It prevents claiming the portfolio is diversified just because it has 10 names.", "What was the main hidden concentration?", "Mega-cap growth exposure showed up through correlations and risk contribution."),
        "return contribution": ("Initial weight multiplied by realised holding total return for the buy-and-hold path.", f"{ret.index[0]} contributed most at {pp(ret.iloc[0]['return_contribution'])}.", "It identifies which holdings actually drove cumulative portfolio return.", "Is return contribution the same as weight?", "No. Each started at 10%, but realised performance created very different percentage-point contributions."),
        "marginal/component risk contribution": ("Weight times marginal contribution to portfolio volatility from the covariance matrix.", f"{risk.index[0]} was the largest risk contributor at {pct(risk.iloc[0]['risk_contribution_pct'])}.", "It answers which holdings drove estimated portfolio volatility.", "Why does this reconcile to total volatility?", "Component contributions are constructed so their sum equals portfolio volatility under the covariance model."),
        "stress testing": ("Observed portfolio, benchmark and holding returns in predefined historical windows.", f"Weakest tested window was {scenarios.sort_values('portfolio_return').iloc[0]['scenario']}.", "It reveals vulnerabilities that average metrics can hide.", "Is this a forecast?", "No. It is a historical sensitivity exercise, useful for asking what exposures to investigate further."),
    }

    lines = ["# Interview Notes\n", "These notes are local-only and intentionally ignored by Git.\n"]
    for concept, (measure, result, why, question, answer) in sections.items():
        lines.append(f"## {concept.title()}\n")
        lines.append(f"- What it measures: {measure}\n")
        lines.append(f"- What our result showed: {result}\n")
        lines.append(f"- Why we used it: {why}\n")
        lines.append("- How calculated: See `src/metrics.py`; calculations use aligned daily adjusted-price returns.\n")
        lines.append("- Key assumption: Historical daily returns are informative enough for retrospective analysis, but not a forecast.\n")
        lines.append("- Limitation: The result is sample-dependent and sensitive to benchmark, period and methodology choices.\n")
        lines.append(f"- Likely interview question: {question}\n")
        lines.append(f"- Concise answer: {answer}\n")
    (ROOT / "INTERVIEW_NOTES.md").write_text("\n".join(lines))


def main() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    results = build_analysis()
    build_readme(results)
    build_interview_notes(results)
    print("Analysis complete.")
    print(results["summary"].to_string(index=False))
    print(results["sanity"].to_string(index=False))


if __name__ == "__main__":
    main()
