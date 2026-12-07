# Cross-Sectional Momentum Backtest

An extension of the [portfolio risk analysis](README.md). The question here is narrower and harder: **does ranking large-cap US stocks on past returns and holding the strongest add value over simply holding all of them, once trading costs are paid?**

## Result

Over 2005-01-03 to 2026-11-30 (21.9 years), the momentum portfolio compounded at 17.4% a year after costs, against 15.5% for an equal-weight portfolio of the same stocks and 10.6% for SPY.

|                           | Momentum   | Equal weight   | SPY    |
|:--------------------------|:-----------|:---------------|:-------|
| CAGR                      | 17.4%      | 15.5%          | 10.6%  |
| Volatility                | 21.3%      | 19.1%          | 18.9%  |
| Sharpe (vs T-bills)       | 0.78       | 0.76           | 0.53   |
| Max drawdown              | -50.1%     | -50.6%         | -55.2% |
| Beta to SPY               | 1.00       | 0.98           | 1.00   |
| One-way turnover per year | 304%       | 30%            | n/a    |

The comparison that matters is momentum against equal weight, because both draw on the same stocks on the same dates and pay the same costs. On that comparison the edge is +2.0 pp a year, with a t-statistic of 0.98: not statistically significant at the 5% level. A block bootstrap puts the 95% interval for the annual difference at -2.2 pp to +5.9 pp. The strategy also took more risk: volatility of 21.3% against 19.1%, which leaves the Sharpe ratios close (0.78 against 0.76).

The large gap to SPY (+6.9 pp a year) should not be read as skill. Most of it is already present in the passive equal-weight portfolio (+4.9 pp a year over SPY), which reflects how the universe was chosen rather than anything the signal did. See [Survivorship bias](#survivorship-bias).

**Conclusion:** the signal points in the expected direction and survives realistic costs, but 22 years of data on 102 stocks cannot distinguish a +2.0 pp edge from luck, and the edge disappears if trading costs exceed about 41 bps per unit traded.

![Growth of $1](outputs/backtest/figures/growth.png)

## Strategy

| Choice | Specification | Reason |
|:--|:--|:--|
| Universe | 102 current large-cap US stocks (approximately the S&P 100) | Liquid enough that a 10 bps cost assumption is defensible |
| Eligibility | Trading on the signal date with at least 12 months of price history | Same rule for the strategy and the benchmark |
| Signal | Return from month t-12 to month t-1 (12-1 momentum) | Standard academic definition; the most recent month is skipped because short-term returns tend to reverse |
| Portfolio | Top 20 stocks by signal, equally weighted | Fixed before running the backtest |
| Rebalance | Monthly; signal at the last close of the month | |
| Execution | At the close 1 trading day after the signal | The portfolio cannot trade on a price it has just used to decide |
| Costs | 10 bps on every unit of notional traded, both buys and sells | Commission, spread and impact for mega-cap names; sensitivity tested below |
| Primary benchmark | Equal weight across the eligible universe, rebalanced monthly with the same costs | Isolates the effect of the signal from the effect of the universe |
| Secondary benchmark | SPY (total return) | Shows what an investor could have bought instead |
| Risk-free rate | 13-week T-bill yield, daily | Rates ranged from zero to above 5% over the period, so a constant would distort Sharpe ratios |

## Is The Edge Real?

|                          | CAGR difference   | Tracking error   |   Information ratio | Months ahead   |   t-stat (Newey-West) | 95% bootstrap interval   |
|:-------------------------|:------------------|:-----------------|--------------------:|:---------------|----------------------:|:-------------------------|
| Momentum vs equal weight | +2.0 pp           | 10.3%            |                0.21 | 58%            |                  0.98 | -2.2 pp to +5.9 pp       |
| Momentum vs SPY          | +6.9 pp           | 9.7%             |                0.67 | 62%            |                  3.41 | +2.6 pp to +10.3 pp      |
| Equal weight vs SPY      | +4.9 pp           | 4.7%             |                0.93 | 65%            |                  5.23 | +2.8 pp to +6.1 pp       |

Inference uses monthly active returns. The t-statistic uses Newey-West standard errors with three lags, because active returns are serially correlated: holdings carry over from month to month. The bootstrap resamples six-month blocks of paired monthly returns, which preserves that dependence and volatility clustering. Both point the same way: the strategy beat equal weight in 58% of months, and the average difference was positive in 83% of bootstrap samples. That is suggestive but well short of the evidence needed to commit capital.

The tracking error against equal weight is 10.3%, so an investor would have endured large swings around the benchmark for a small average gain. The information ratio of 0.21 summarises that trade-off.

## Trading Costs

The strategy replaced an average of 4.7 of its 20 holdings each month, a one-way turnover of 304% a year compared with 30% for equal weight. At the base-case cost this reduced the strategy's return by 0.7 pp a year.

|   Cost (bps per unit traded) | Momentum CAGR   | Equal-weight CAGR   | Difference   |
|-----------------------------:|:----------------|:--------------------|:-------------|
|                            0 | 18.2%           | 15.5%               | +2.6 pp      |
|                            5 | 17.8%           | 15.5%               | +2.3 pp      |
|                           10 | 17.4%           | 15.5%               | +2.0 pp      |
|                           20 | 16.7%           | 15.4%               | +1.3 pp      |
|                           30 | 16.0%           | 15.3%               | +0.7 pp      |
|                           50 | 14.6%           | 15.2%               | -0.6 pp      |

![Cost sensitivity](outputs/backtest/figures/cost_sensitivity.png)

The break-even cost of 41 bps is comfortably above realistic costs for the largest US stocks, so costs alone do not eliminate the edge here. In a smaller-cap universe, where spreads and market impact are larger, they would.

## When It Works And When It Fails

| Period                       | Momentum   | Equal weight   | SPY    | Momentum minus equal weight (annualised)   |
|:-----------------------------|:-----------|:---------------|:-------|:-------------------------------------------|
| 2005-2007 pre-crisis         | 87.3%      | 58.5%          | 27.7%  | +6.7 pp                                    |
| 2008-2009 crisis and rebound | -18.4%     | -1.5%          | -20.1% | -8.9 pp                                    |
| 2010-2019 expansion          | 580.6%     | 430.8%         | 252.8% | +3.0 pp                                    |
| 2020-2021 pandemic           | 58.7%      | 58.1%          | 52.3%  | +0.2 pp                                    |
| 2022-2026 rate cycle         | 104.2%     | 77.2%          | 64.4%  | +3.3 pp                                    |

![Calendar-year active return](outputs/backtest/figures/calendar_active_returns.png)

The worst three-month stretch against equal weight was 2009-03 to 2009-05, when momentum lagged by 27.2 percentage points. This is the well-documented momentum crash. After a year of falling markets, the stocks with the best trailing returns were defensive: going into that period the portfolio held 25% in Health Care, 20% in Consumer Staples and 15% in Communication Services. Its six-month beta was 0.82 against 0.97 for equal weight. When the market rebounded sharply from its March 2009 low, the recovery was led by the beaten-down financials and cyclicals the portfolio did not own.

![Rolling beta](outputs/backtest/figures/rolling_beta.png)

The rolling beta shows this is a recurring feature rather than a one-off. Momentum's market exposure is not a fixed property of the strategy: it inherits the beta of whatever has recently performed well, and the middle 90% of its six-month beta readings spans 0.71 to 1.56, against 0.74 to 1.07 for equal weight. That makes it vulnerable at sharp turning points. The fall in equal weight's beta during 2026 reflects SPY's concentration: a handful of mega-caps drove most of the index's daily moves, which an equal-weight portfolio does not share.

## What The Strategy Is Exposed To

![Sector tilts](outputs/backtest/figures/sector_tilts.png)

On average the strategy was overweight Information Technology by 6.5 pp and underweight Consumer Staples by 4.2 pp. Part of its return over this period is therefore a bet on the technology sector, which happened to lead the market for most of the sample. Without a sector-neutral version, this backtest cannot separate stock selection from sector rotation.

Applying the [risk contribution method](README.md#portfolio-risk--diversification) from the main analysis to the current 20 holdings, using the trailing year of returns: Information Technology accounts for 20% of capital but 45% of estimated volatility, and the three largest risk contributors (INTC, AMD, CAT) account for 41%. An equally weighted portfolio does not have equal risk, the same finding as in the main analysis.

## Robustness

The headline specification was fixed before running the backtest. The grid below varies the lookback and the number of holdings to check that the result does not depend on that one choice. It was not used to pick the best variant.

![Robustness grid](outputs/backtest/figures/robustness_grid.png)

8 of 9 variants beat equal weight after costs. The more consistent pattern is across columns: averaged over lookbacks, the edge is +5.6 pp with 10 holdings, +1.7 pp with 20 and +0.2 pp with 30. That is what a genuine ranking signal should produce: the further down the ranking the portfolio reaches, the more it resembles the benchmark. Concentration also raises volatility and stock-specific risk, so the top-10 results lean heavily on a few names and are less reliable than the averages suggest.

## Bias Controls

### Look-ahead bias
Signals use only closing prices up to and including the signal date, and trades fill one trading day later. Tests in `tests/test_backtest.py` check this directly: changing every price after a given date leaves all earlier portfolio decisions unchanged, and a price jump on the execution day is not earned by the incoming position.

### Survivorship bias
The universe is today's largest companies, so it excludes every stock that was large in 2005 and later collapsed, merged or shrank out of the index. This inflates the returns of any long-only portfolio drawn from it. The +4.9 pp a year by which the passive equal-weight portfolio beat SPY gives a sense of the scale, although equal weighting itself also contributes to that gap.

The effect on the momentum comparison is less clear. Companies that failed usually fell for months beforehand, so momentum would have sold them while equal weight kept holding them; including them would probably help momentum relative to the benchmark. On the other hand, the universe contains companies that are large today because they rose steadily for years, which is exactly what momentum buys. Without point-in-time constituent data (for example from CRSP or Compustat) the net direction cannot be determined, which is a further reason not to rely on the measured edge.

### Data quality
Adjusted prices come from Yahoo Finance via `yfinance`. Every daily move larger than 50% is listed in `outputs/backtest/data_quality.csv` and was checked against known events:

| ticker   | largest_move_date   | largest_daily_move   |
|:---------|:--------------------|:---------------------|
| AIG      | 2009-03-16          | 66.0%                |
| AMD      | 2016-04-22          | 52.3%                |
| C        | 2008-11-24          | 57.8%                |
| MS       | 2008-10-13          | 87.0%                |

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
