# Portfolio Risk & Performance Analytics

This project analyses whether an equal-weight portfolio of 10 US large-cap equities generated sufficient return for the risks it took, and where those risks came from. The emphasis is on defensible calculation, benchmark-aware interpretation, and the distinction between capital allocation, return contribution and risk contribution.

## Investment Question

Is this portfolio generating sufficient returns for the risks it takes, where are those risks coming from, and what does the analysis imply about its construction?

## Project Summary

| measure                        | result                   |
|:-------------------------------|:-------------------------|
| Analysis period                | 2021-01-04 to 2026-08-31 |
| Portfolio total return         | 179.3%                   |
| SPY total return               | 123.5%                   |
| Annualised return / volatility | 20.0% / 15.5%            |
| Sharpe / Sortino               | 1.16 / 1.69              |
| Beta vs SPY                    | 0.84                     |
| Max drawdown                   | -18.1%                   |
| Largest volatility contributor | AMZN (16.2%)             |

## Portfolio & Benchmark

The portfolio is deliberately selected across different sectors and economic exposures, using equal starting weights. It is not assumed to be well diversified; diversification quality is tested through correlations and volatility contribution.

Benchmark: SPY, used as a broad US equity-market proxy.

| ticker   | name              | sector                 | weight   | ending_weight   | exposure                               |
|:---------|:------------------|:-----------------------|:---------|:----------------|:---------------------------------------|
| AAPL     | Apple             | Information Technology | 10%      | 8.9%            | Mega-cap growth / consumer hardware    |
| MSFT     | Microsoft         | Information Technology | 10%      | 8.8%            | Mega-cap growth / enterprise software  |
| AMZN     | Amazon            | Consumer Discretionary | 10%      | 5.9%            | E-commerce / cloud / growth            |
| GOOGL    | Alphabet          | Communication Services | 10%      | 14.2%           | Digital advertising / cloud / growth   |
| JPM      | JPMorgan Chase    | Financials             | 10%      | 11.7%           | Banks / credit / rates                 |
| XOM      | Exxon Mobil       | Energy                 | 10%      | 17.2%           | Oil and gas / commodity cycle          |
| JNJ      | Johnson & Johnson | Health Care            | 10%      | 7.1%            | Defensive health care                  |
| PG       | Procter & Gamble  | Consumer Staples       | 10%      | 4.4%            | Defensive consumer staples             |
| CAT      | Caterpillar       | Industrials            | 10%      | 17.2%           | Cyclicals / machinery / infrastructure |
| NEE      | NextEra Energy    | Utilities              | 10%      | 4.6%            | Utilities / renewables / rates         |

Concentration: the equal-weight Herfindahl-Hirschman Index is 0.10. This reflects capital concentration only, not risk concentration.

## Key Findings

- The portfolio returned 179.3% over 2021-01-04 to 2026-08-31, versus 123.5% for SPY. Its annualised return was 20.0% with 15.5% volatility, so performance needs to be judged through risk, not return alone.

- Benchmark-relative results were mixed: beta was 0.84, tracking error was 7.2%, and the information ratio was 0.52. This indicates the portfolio remained strongly equity-market sensitive while taking meaningful active risk versus SPY.

- Equal capital weights did not produce equal risk weights. AMZN alone contributed 16.2% of estimated portfolio volatility, and the top three risk contributors accounted for 43.4%.

- Sector variety did not eliminate common exposure: mega-cap growth holdings were 40.0% of starting capital but 55.1% of estimated volatility. The highest pairwise daily-return correlation was AMZN / GOOGL at 0.62.

- In the weakest selected stress window (2022 rate shock, 2022-01-03 to 2022-10-14), the portfolio returned -14.1% versus -23.8% for SPY. The largest negative contributors were AMZN, GOOGL, showing where downside came through in that episode.

## Performance & Benchmark

![Portfolio vs SPY cumulative performance](outputs/figures/cumulative_performance.png)

The portfolio's realised excess total return versus SPY was 55.8%. Its Sharpe ratio was 1.16 and Sortino ratio was 1.69, using a 2% annual risk-free-rate assumption. These figures should be interpreted as realised historical ratios, not forecasts.

Rolling 12-month returns show whether benchmark-relative performance was persistent or concentrated in specific windows:

![Rolling 12-month returns](outputs/figures/rolling_12m_returns.png)

## Risk & Downside

![Portfolio vs SPY drawdown](outputs/figures/drawdowns.png)

Maximum drawdown was -18.1%. Historical daily VaR was 1.6% at 95% confidence and 2.7% at 99% confidence. CVaR / Expected Shortfall was 2.2% at 95% and 3.5% at 99%, describing the average loss on days beyond the VaR threshold.

The main drawdown path was:

| series    | peak_date   | trough_date   | recovery_date   | max_drawdown   |   calendar_days_to_recovery |
|:----------|:------------|:--------------|:----------------|:---------------|----------------------------:|
| Portfolio | 2025-01-29  | 2025-04-08    | 2025-07-01      | -18.1%         |                          84 |
| SPY       | 2022-01-03  | 2022-10-12    | 2023-12-13      | -24.5%         |                         427 |

## Diversification & Risk Contribution

![Portfolio allocation](outputs/figures/allocation.png)

![Correlation matrix](outputs/figures/correlation_matrix.png)

![Risk contribution](outputs/figures/risk_contribution.png)

Equal capital weights are easy to explain, but they do not imply equal risk exposure. Risk contribution is estimated from the annualised covariance matrix: each holding's component contribution equals its portfolio weight multiplied by its marginal contribution to portfolio volatility, and the components reconcile to total portfolio volatility.

![Exposure summary](outputs/figures/exposure_summary.png)

| cluster | starting_weight | ending_weight | return_contribution_share | risk_contribution_pct |
|:--|--:|--:|--:|--:|
| Mega-cap growth | 40.0% | 37.8% | 36.5% | 55.1% |
| Real economy cyclicals | 20.0% | 34.4% | 42.5% | 18.8% |
| Financial cyclicals | 10.0% | 11.7% | 12.6% | 9.7% |
| Rate-sensitive defensive | 10.0% | 4.6% | 1.6% | 8.3% |
| Defensive | 20.0% | 11.5% | 6.8% | 8.0% |

## Return Contribution

![Return contribution](outputs/figures/return_contribution.png)

CAT made the largest positive contribution to portfolio total return at 38.1%, while PG was the weakest contributor at 2.2%. This is different from portfolio weight: each holding started at 10%, but contribution depends on realised holding return.

## Stress Analysis

![Stress scenarios](outputs/figures/stress_scenarios.png)

The scenarios are historical windows within the available data, not hypothetical forecasts:

| scenario                | start      | end        | portfolio_return   | benchmark_return   | relative_return   |
|:------------------------|:-----------|:-----------|:-------------------|:-------------------|:------------------|
| 2022 rate shock         | 2022-01-03 | 2022-10-14 | -14.1%             | -23.8%             | 9.7%              |
| Regional banking stress | 2023-03-08 | 2023-03-24 | 1.3%               | -0.3%              | 1.5%              |
| 2025 tariff sell-off    | 2025-04-02 | 2025-04-08 | -11.1%             | -11.5%             | 0.4%              |

These windows are useful because they expose different vulnerabilities: rising-rate pressure, financial-sector stress, and broad equity sell-off behaviour. They should not be treated as a full stress-testing framework.

Largest negative holding contributors by scenario:

| scenario                | ticker   | return_contribution   |
|:------------------------|:---------|:----------------------|
| 2022 rate shock         | AMZN     | -3.6%                 |
| 2022 rate shock         | GOOGL    | -3.3%                 |
| 2025 tariff sell-off    | AAPL     | -2.3%                 |
| 2025 tariff sell-off    | CAT      | -1.7%                 |
| Regional banking stress | CAT      | -1.2%                 |
| Regional banking stress | JPM      | -1.0%                 |

## Portfolio Implications

- Apparent sector diversification should be checked against correlation and risk contribution, especially for mega-cap growth exposure.
- Holdings with strong return contribution but high volatility contribution deserve separate interpretation: they may have helped returns while increasing downside sensitivity.
- Benchmark-relative conclusions depend on whether active return compensated for tracking error, not just whether the portfolio beat or lagged SPY.
- Drawdown and scenario analysis suggest which exposures an investor might investigate further under adverse market conditions.

This is analytical interpretation, not personalised investment advice.

## Methodology & Assumptions

- Data source: adjusted close prices from `yfinance`, cached locally when the pipeline runs.
- Analysis period: 2021-01-04 to 2026-08-31, the latest completed trading day available in the downloaded dataset.
- Return frequency: daily simple returns.
- Annualisation: 252 trading days.
- Risk-free rate: 2% annual, used for Sharpe and Sortino.
- Portfolio weights: 10% starting weight per holding; portfolio returns use a buy-and-hold path, so weights drift with realised holding performance.
- Benchmark: SPY, aligned to the same trading dates.
- VaR/CVaR: historical daily return distribution, reported as positive losses.
- Dividends and corporate actions: handled through adjusted prices.
- Risk contribution: covariance-based marginal and component contribution to annualised volatility using the starting equal-weight allocation as the strategic risk exposure.

## Limitations

- The portfolio is illustrative and hand selected; results should not be read as proof of superior security selection.
- Historical return, volatility and covariance estimates are sample-dependent and may not persist.
- SPY is a useful broad benchmark, but it is not a perfect benchmark for a 10-stock equal-weight portfolio.
- Historical stress windows show observed behaviour during specific episodes, not all possible future states.
- The analysis does not model transaction costs, taxes, intraday liquidity, currency effects or investor-specific constraints.

## Repository Structure

```text
data/                  Local yfinance cache, excluded from Git
notebooks/             Analytical notebooks
src/                   Reusable data, portfolio, metrics and visualisation code
outputs/               Generated figures and summary tables
tests/                 Focused tests for critical calculations
scripts/run_analysis.py End-to-end reproducible pipeline
```

## Reproducing The Analysis

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_analysis.py
python scripts/execute_notebooks.py
pytest
```
