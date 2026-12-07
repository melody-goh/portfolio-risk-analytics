# Portfolio Risk & Performance Analytics

[![tests](https://github.com/melody-goh/portfolio-risk-analytics/actions/workflows/tests.yml/badge.svg)](https://github.com/melody-goh/portfolio-risk-analytics/actions/workflows/tests.yml)

Two connected analyses of US large-cap equities, built as a reproducible Python pipeline:

1. **Portfolio risk analysis** (this page): whether a 10-stock portfolio earned enough for the risk it took, where that risk came from, and how portfolio construction affected the result.
2. **[Momentum strategy backtest](BACKTEST.md)**: whether buying the stocks with the strongest past-year returns beats an equal-weight portfolio of the same 100 or so stocks after trading costs, from 2005 to 2026.

## Highlights

- **Risk concentration:** the 10 holdings started at equal weights, yet mega-cap growth names were 40.0% of capital and 55.1% of estimated volatility.
- **Downside:** in the 2022 rate shock the portfolio returned -13.1% against -23.8% for SPY, with a beta of 0.84.
- **Momentum backtest:** beat an equal-weight portfolio of the same stocks by 2.0 pp a year after trading costs, but the edge is not statistically significant (Newey-West t = 0.98), and a power calculation shows the 22-year sample could only have reliably detected an edge above about 6.2 pp a year. A four-factor regression confirms the strategy captures the standard momentum factor (loading 0.47, t = 14.7) and leaves no alpha beyond it (0.1% a year, t = 0.04).
- **Stock selection, not sector rotation:** a Brinson-Fachler attribution splits the 2.7 pp a year of active return before costs into +0.0 pp from sector allocation and +2.7 pp from stock selection, despite a persistent Information Technology overweight. Ranking stocks against their own sector instead cut sector concentration by 41% and raised the edge to 3.2 pp (t = 1.64), still short of significance.
- **Survivorship bias, estimated:** an equal-weight portfolio of today's large caps shows 4.5% a year of alpha (t = 7.2) that standard factors do not explain when tested back to 2005, most likely the gain from knowing in hindsight which companies would grow largest.
- **Engineering:** an installable package with a command-line interface; tests cover look-ahead bias, trade timing, cost accounting and an offline end-to-end run of the full study; CI runs lint and tests on every push; dependencies are pinned and each run records content hashes of its input data.

## Investment Question

Is this portfolio generating sufficient returns for the risks it takes, where are those risks coming from, and what does the analysis imply about its construction?

## Project Summary

| measure                        | result                   |
|:-------------------------------|:-------------------------|
| Analysis period                | 2021-01-04 to 2026-08-27 |
| Portfolio total return         | 179.3%                   |
| SPY total return               | 125.2%                   |
| Annualised return / volatility | 20.0% / 15.5%            |
| Sharpe / Sortino               | 1.16 / 1.70              |
| Beta vs SPY                    | 0.84                     |
| Max drawdown                   | -18.1%                   |
| Largest volatility contributor | AMZN (16.2%)             |

## Portfolio

The portfolio is initialized at equal 10% weights and then held without periodic rebalancing. Weights therefore drift with realised performance. SPY is used as the broad US equity benchmark, and the analysis uses completed daily observations available through 2026-08-27.

| ticker   | name              | sector                 | weight   | ending_weight   | weight_change   | exposure                               |
|:---------|:------------------|:-----------------------|:---------|:----------------|:----------------|:---------------------------------------|
| AAPL     | Apple             | Information Technology | 10%      | 9.0%            | -1.0 pp         | Mega-cap growth / consumer hardware    |
| MSFT     | Microsoft         | Information Technology | 10%      | 8.7%            | -1.3 pp         | Mega-cap growth / enterprise software  |
| AMZN     | Amazon            | Consumer Discretionary | 10%      | 5.8%            | -4.2 pp         | E-commerce / cloud / growth            |
| GOOGL    | Alphabet          | Communication Services | 10%      | 14.3%           | +4.3 pp         | Digital advertising / cloud / growth   |
| JPM      | JPMorgan Chase    | Financials             | 10%      | 11.6%           | +1.6 pp         | Banks / credit / rates                 |
| XOM      | Exxon Mobil       | Energy                 | 10%      | 16.8%           | +6.8 pp         | Oil and gas / commodity cycle          |
| JNJ      | Johnson & Johnson | Health Care            | 10%      | 7.1%            | -2.9 pp         | Defensive health care                  |
| PG       | Procter & Gamble  | Consumer Staples       | 10%      | 4.3%            | -5.7 pp         | Defensive consumer staples             |
| CAT      | Caterpillar       | Industrials            | 10%      | 17.8%           | +7.8 pp         | Cyclicals / machinery / infrastructure |
| NEE      | NextEra Energy    | Utilities              | 10%      | 4.6%            | -5.4 pp         | Utilities / renewables / rates         |

Starting HHI was 0.10; ending HHI was 0.12. This measures capital concentration only, not risk concentration.

## Key Findings

### 1. Benchmark-relative performance was strong, but sample-dependent.
The portfolio returned 179.3% versus 125.2% for SPY, with beta of 0.84. Tracking error was 7.2% and the information ratio was 0.50, so realised excess return historically compensated positively for benchmark-relative risk; this should not be interpreted as evidence of persistent alpha.

### 2. Equal starting capital did not translate into equal risk allocation.
AMZN contributed 16.2% of estimated portfolio volatility despite a 10% starting weight, and the top three risk contributors accounted for 43.4%. Mega-cap growth holdings were 40.0% of starting capital but 55.1% of estimated volatility, showing how common exposures can remain hidden behind sector labels.

### 3. Buy-and-hold allocation drift materially changed the portfolio.
Without rebalancing, CAT rose from 10.0% to 17.8% of portfolio value, while PG fell from 10.0% to 4.3%. The implication is not that drift is inherently good or bad, but that an initially equal allocation does not stay equal unless rebalancing is part of the process.

### 4. Downside behaviour was uneven across stress windows.
The portfolio's maximum drawdown was -18.1%, compared with SPY's -24.5%. In the weakest selected stress window (2022 rate shock), the portfolio returned -13.1% versus -23.8% for SPY, while the regional banking stress case showed JPM-specific weakness partly offset by other holdings.

## Performance Vs Benchmark

![Portfolio vs SPY cumulative performance](outputs/figures/cumulative_performance.png)

The portfolio's realised excess total return versus SPY was 54.2 percentage points. Its Sharpe ratio was 1.16 and Sortino ratio was 1.70, using a 2% annual risk-free-rate assumption.

![Rolling 12-month returns](outputs/figures/rolling_12m_returns.png)

## Portfolio Risk & Diversification

![Portfolio allocation](outputs/figures/allocation.png)

![Correlation matrix](outputs/figures/correlation_matrix.png)

The highest pairwise daily-return correlation was AMZN / GOOGL at 0.62. This supports the core diversification question: number of holdings and sector variety do not necessarily produce differentiated risk exposure.

![Risk contribution](outputs/figures/risk_contribution.png)

Risk contribution is estimated from the annualised covariance matrix. Each holding's component contribution equals its portfolio weight multiplied by its marginal contribution to portfolio volatility, and the components reconcile to total portfolio volatility.

![Exposure summary](outputs/figures/exposure_summary.png)

| cluster | starting_weight | ending_weight | return_contribution_share | risk_contribution_pct |
|:--|--:|--:|--:|--:|
| Mega-cap growth | 40.0% | 37.7% | 36.4% | 55.1% |
| Real economy cyclicals | 20.0% | 34.6% | 42.8% | 18.8% |
| Financial cyclicals | 10.0% | 11.6% | 12.5% | 9.7% |
| Rate-sensitive defensive | 10.0% | 4.6% | 1.7% | 8.3% |
| Defensive | 20.0% | 11.4% | 6.6% | 8.0% |

## Return Contribution

![Return contribution](outputs/figures/return_contribution.png)

CAT contributed approximately 39.6 percentage points to the portfolio's cumulative return, while PG contributed approximately 2.0 percentage points. This is different from holding return and different from portfolio weight.

## Downside & Stress Behaviour

![Portfolio vs SPY drawdown](outputs/figures/drawdowns.png)

Historical daily VaR was 1.6% at 95% confidence and 2.7% at 99% confidence. CVaR / Expected Shortfall was 2.2% at 95% and 3.5% at 99%, describing the average loss on days beyond the VaR threshold.

| series    | peak_date   | trough_date   | recovery_date   | max_drawdown   |   calendar_days_to_recovery |
|:----------|:------------|:--------------|:----------------|:---------------|----------------------------:|
| Portfolio | 2025-01-29  | 2025-04-08    | 2025-07-01      | -18.1%         |                          84 |
| SPY       | 2022-01-03  | 2022-10-12    | 2023-12-13      | -24.5%         |                         427 |

![Stress scenarios](outputs/figures/stress_scenarios.png)

| scenario                | start      | end        | portfolio_return   | benchmark_return   | relative_return   |
|:------------------------|:-----------|:-----------|:-------------------|:-------------------|:------------------|
| 2022 rate shock         | 2022-01-03 | 2022-10-14 | -13.1%             | -23.8%             | 10.7 pp           |
| Regional banking stress | 2023-03-08 | 2023-03-24 | -0.5%              | -0.3%              | -0.2 pp           |
| 2025 tariff sell-off    | 2025-04-02 | 2025-04-08 | -12.0%             | -11.5%             | -0.5 pp           |

| scenario                | interpretation                                                                                                                  |
|:------------------------|:--------------------------------------------------------------------------------------------------------------------------------|
| 2022 rate shock         | Broad 2022 equity/rate-pressure window; losses were concentrated in growth holdings, while the portfolio fell less than SPY.    |
| Regional banking stress | Sector-specific financial stress case; JPM was weak, but offsets from other holdings kept the overall portfolio impact limited. |
| 2025 tariff sell-off    | Short broad equity sell-off; portfolio and SPY losses were similar, showing limited short-window protection.                    |

Largest negative holding contributors by scenario:

| scenario                | ticker   | contribution_to_scenario_return   |
|:------------------------|:---------|:----------------------------------|
| 2022 rate shock         | GOOGL    | -4.2 pp                           |
| 2022 rate shock         | MSFT     | -3.7 pp                           |
| 2025 tariff sell-off    | XOM      | -3.0 pp                           |
| 2025 tariff sell-off    | AAPL     | -2.3 pp                           |
| Regional banking stress | XOM      | -1.7 pp                           |
| Regional banking stress | CAT      | -1.3 pp                           |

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
- Analysis period: 2021-01-04 to 2026-08-27. The end date is fixed to avoid including potentially incomplete later observations from the local cache.
- Return frequency: daily simple returns.
- Annualisation: 252 trading days.
- Risk-free rate: 2% annual, used for Sharpe and Sortino. Here the Sharpe ratio compares compound annual return with that constant rate, which suits a single buy-and-hold portfolio; the momentum backtest uses daily returns in excess of actual T-bill rates, the usual convention when comparing strategies over a period when rates moved from zero to 5%.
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
