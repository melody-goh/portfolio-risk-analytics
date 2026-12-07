from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def write_notebook(path: Path, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, path)


def main() -> None:
    write_notebook(
        ROOT / "notebooks" / "01_portfolio_overview.ipynb",
        [
            nbf.v4.new_markdown_cell("# Portfolio Overview\n\nThis notebook introduces the portfolio, data source, benchmark and construction checks."),
            nbf.v4.new_code_cell("from pathlib import Path\n\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n\nfrom portfolio_analytics.portfolio import ANALYSIS_END_DATE, BENCHMARK, START_DATE, equal_weights, hhi, portfolio_table\nfrom portfolio_analytics.data import download_adjusted_prices, clean_price_data, returns_from_prices, data_quality_summary\nfrom portfolio_analytics.metrics import ending_weights\nfrom portfolio_analytics.visualisation import plot_allocation\n\nOUTPUTS = ROOT / 'outputs'\nFIGURES = OUTPUTS / 'figures'"),
            nbf.v4.new_markdown_cell("## Portfolio Construction\n\nThe portfolio starts with equal 10% weights across 10 US large-cap equities and is then held without periodic rebalancing. Equal starting capital is a simple baseline, not proof of risk diversification."),
            nbf.v4.new_code_cell("holdings = portfolio_table()\nholdings"),
            nbf.v4.new_code_cell("weights = equal_weights()\nprint(f'Starting weights sum: {weights.sum():.2f}')\nprint(f'Starting capital HHI: {hhi(weights):.2f}')"),
            nbf.v4.new_markdown_cell("## Data Acquisition And Alignment\n\nAdjusted prices are used so splits and distributions are reflected in the return series. All assets and SPY are aligned on common trading dates before returns are calculated."),
            nbf.v4.new_code_cell("tickers = list(weights.index) + [BENCHMARK]\nraw_prices = download_adjusted_prices(tickers, START_DATE, cache_path=ROOT / 'data' / 'adjusted_prices.csv')\nanalysis_raw_prices = raw_prices.loc[:ANALYSIS_END_DATE]\nprices = clean_price_data(analysis_raw_prices, BENCHMARK, expected_tickers=tickers)\nreturns = returns_from_prices(prices)\nfinal_weights = ending_weights(returns[weights.index], weights)\nplot_allocation(weights, FIGURES / 'allocation.png', final_weights)\ndata_quality_summary(analysis_raw_prices, prices, returns, tickers, BENCHMARK)"),
        ],
    )

    write_notebook(
        ROOT / "notebooks" / "02_performance_and_risk.ipynb",
        [
            nbf.v4.new_markdown_cell("# Performance And Risk\n\nThis notebook evaluates portfolio performance against SPY, then adds risk-adjusted and downside measures."),
            nbf.v4.new_code_cell("from pathlib import Path\n\nimport pandas as pd\n\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n\nfrom portfolio_analytics.portfolio import ANALYSIS_END_DATE, BENCHMARK, RISK_FREE_RATE, START_DATE, TRADING_DAYS, equal_weights\nfrom portfolio_analytics.data import download_adjusted_prices, clean_price_data, returns_from_prices\nfrom portfolio_analytics.metrics import cumulative_returns, drawdown, performance_summary, portfolio_returns, rolling_return\nfrom portfolio_analytics.visualisation import plot_cumulative_performance, plot_drawdowns, plot_rolling_active_return\n\nOUTPUTS = ROOT / 'outputs'\nFIGURES = OUTPUTS / 'figures'"),
            nbf.v4.new_code_cell("weights = equal_weights()\ntickers = list(weights.index) + [BENCHMARK]\nraw_prices = download_adjusted_prices(tickers, START_DATE, cache_path=ROOT / 'data' / 'adjusted_prices.csv')\nprices = clean_price_data(raw_prices.loc[:ANALYSIS_END_DATE], BENCHMARK, expected_tickers=tickers)\nreturns = returns_from_prices(prices)\nasset_returns = returns[weights.index]\nbenchmark_returns = returns[BENCHMARK]\nport_returns = portfolio_returns(asset_returns, weights)"),
            nbf.v4.new_markdown_cell("## Portfolio Versus Benchmark\n\nReturn is evaluated alongside benchmark-relative risk. SPY is not perfect for this concentrated 10-stock portfolio, but it is a transparent broad US equity comparison."),
            nbf.v4.new_code_cell("cumulative = pd.concat([cumulative_returns(port_returns), cumulative_returns(benchmark_returns)], axis=1)\ncumulative.columns = ['Portfolio', 'SPY']\nplot_cumulative_performance(cumulative, FIGURES / 'cumulative_performance.png')\ncumulative.tail()"),
            nbf.v4.new_code_cell("summary = performance_summary(port_returns, benchmark_returns, RISK_FREE_RATE, TRADING_DAYS)\nsummary"),
            nbf.v4.new_markdown_cell("## Drawdown And Downside Risk\n\nDrawdown describes the investor's path experience, while historical VaR/CVaR summarise realised daily tail losses under a positive-loss convention."),
            nbf.v4.new_code_cell("drawdowns = pd.concat([drawdown(port_returns), drawdown(benchmark_returns)], axis=1)\ndrawdowns.columns = ['Portfolio', 'SPY']\nplot_drawdowns(drawdowns, FIGURES / 'drawdowns.png')\ndrawdowns.min()"),
            nbf.v4.new_code_cell("rolling = pd.concat([rolling_return(port_returns, 252), rolling_return(benchmark_returns, 252), rolling_return(port_returns, 252) - rolling_return(benchmark_returns, 252)], axis=1).dropna()\nrolling.columns = ['Portfolio', 'SPY', 'Active']\nplot_rolling_active_return(rolling, FIGURES / 'rolling_12m_returns.png')\nrolling.tail()"),
        ],
    )

    write_notebook(
        ROOT / "notebooks" / "03_portfolio_analysis.ipynb",
        [
            nbf.v4.new_markdown_cell("# Portfolio Analysis\n\nThis notebook tests whether apparent diversification translated into meaningful diversification of return and risk."),
            nbf.v4.new_code_cell("from pathlib import Path\n\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n\nfrom portfolio_analytics.portfolio import ANALYSIS_END_DATE, BENCHMARK, START_DATE, equal_weights, portfolio_table\nfrom portfolio_analytics.data import download_adjusted_prices, clean_price_data, returns_from_prices\nfrom portfolio_analytics.metrics import portfolio_returns, return_contribution, risk_contribution, scenario_returns\nfrom portfolio_analytics.visualisation import plot_correlation, plot_exposure_summary, plot_return_contribution, plot_risk_contribution, plot_stress_scenarios\n\nOUTPUTS = ROOT / 'outputs'\nFIGURES = OUTPUTS / 'figures'"),
            nbf.v4.new_code_cell("weights = equal_weights()\ntickers = list(weights.index) + [BENCHMARK]\nraw_prices = download_adjusted_prices(tickers, START_DATE, cache_path=ROOT / 'data' / 'adjusted_prices.csv')\nprices = clean_price_data(raw_prices.loc[:ANALYSIS_END_DATE], BENCHMARK, expected_tickers=tickers)\nreturns = returns_from_prices(prices)\nasset_returns = returns[weights.index]\nbenchmark_returns = returns[BENCHMARK]\nport_returns = portfolio_returns(asset_returns, weights)"),
            nbf.v4.new_markdown_cell("## Correlation Diversification\n\nSector labels help describe exposures, but correlations test whether holdings actually moved differently day to day."),
            nbf.v4.new_code_cell("corr = asset_returns.corr()\nplot_correlation(corr, FIGURES / 'correlation_matrix.png')\ncorr"),
            nbf.v4.new_markdown_cell("## Return Contribution Versus Risk Contribution\n\nStarting weight, return contribution and risk contribution answer different questions. The analysis keeps them separate to avoid overstating what an equal initial allocation achieves."),
            nbf.v4.new_code_cell("ret_contrib = return_contribution(asset_returns, weights)\nplot_return_contribution(ret_contrib, FIGURES / 'return_contribution.png')\nret_contrib"),
            nbf.v4.new_code_cell("risk_contrib = risk_contribution(asset_returns, weights)\nplot_risk_contribution(risk_contrib, FIGURES / 'risk_contribution.png')\nprint(f'Risk contribution reconciliation: {risk_contrib.risk_contribution_pct.sum():.6f}')\nrisk_contrib"),
            nbf.v4.new_markdown_cell("## Exposure Clusters\n\nThis groups holdings by shared economic exposure. The purpose is to test whether apparent sector spread still leaves the portfolio with hidden common risk."),
            nbf.v4.new_code_cell("merged = ret_contrib.join(risk_contrib[['risk_contribution_pct']]).join(portfolio_table().set_index('ticker')[['cluster']])\nmerged['ending_weight'] = merged['weight'] * (1 + merged['holding_total_return']) / (1 + ret_contrib['return_contribution'].sum())\nexposure = merged.groupby('cluster').agg(starting_weight=('weight', 'sum'), ending_weight=('ending_weight', 'sum'), return_contribution=('return_contribution', 'sum'), risk_contribution_pct=('risk_contribution_pct', 'sum')).reset_index()\nexposure['return_contribution_share'] = exposure['return_contribution'] / ret_contrib['return_contribution'].sum()\nexposure = exposure.sort_values('risk_contribution_pct', ascending=False)\nplot_exposure_summary(exposure, FIGURES / 'exposure_summary.png')\nexposure"),
            nbf.v4.new_markdown_cell("## Historical Stress Scenarios\n\nThese windows are observed historical episodes within the sample. They reveal vulnerabilities during specific conditions, but they are not forecasts or causal proof."),
            nbf.v4.new_code_cell("scenarios = {\n    '2022 rate shock': ('2022-01-03', '2022-10-14'),\n    'Regional banking stress': ('2023-03-08', '2023-03-24'),\n    '2025 tariff sell-off': ('2025-04-02', '2025-04-08'),\n}\nscenario_summary, scenario_holdings = scenario_returns(asset_returns, benchmark_returns, weights, scenarios)\nplot_stress_scenarios(scenario_summary, FIGURES / 'stress_scenarios.png')\nscenario_summary"),
            nbf.v4.new_code_cell("scenario_holdings.sort_values(['scenario', 'return_contribution']).groupby('scenario').head(3)"),
        ],
    )


if __name__ == "__main__":
    main()
