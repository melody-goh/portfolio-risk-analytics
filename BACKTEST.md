# Cross-Sectional Momentum Backtest

An extension of the [portfolio risk analysis](README.md). The question here is narrower and harder: **does ranking large-cap US stocks on past returns and holding the strongest add value over simply holding all of them, once trading costs are paid?**

## Result

Over 2005-01-03 to 2026-11-30 (21.9 years), the momentum portfolio compounded at 17.4% a year after costs, against 15.5% for an equal-weight portfolio of the same stocks and 10.6% for SPY.

|                            | Momentum   | Equal weight   | SPY    |
|:---------------------------|:-----------|:---------------|:-------|
| CAGR                       | 17.4%      | 15.5%          | 10.6%  |
| Volatility                 | 21.3%      | 19.1%          | 18.9%  |
| Sharpe (excess of T-bills) | 0.78       | 0.75           | 0.53   |
| Max drawdown               | -50.1%     | -50.6%         | -55.2% |
| Beta to SPY                | 1.00       | 0.98           | 1.00   |
| One-way turnover per year  | 304%       | 30%            | n/a    |

The comparison that matters is momentum against equal weight, because both draw on the same stocks on the same dates and pay the same costs. On that comparison the edge is +2.0 pp a year, with a t-statistic of 0.98: not statistically significant at the 5% level. A block bootstrap puts the 95% interval for the annual difference at -2.2 pp to +5.9 pp. The strategy also took more risk, with volatility of 21.3% against 19.1%, so the Sharpe ratios are close (0.78 against 0.75).

The gap to SPY (+6.9 pp a year) should not be read as skill. Most of it is already present in the passive equal-weight portfolio (+4.9 pp a year over SPY), which reflects how the universe was chosen rather than anything the signal did. See [Survivorship bias](#survivorship-bias).

**Conclusion:** the implementation does what it claims: the gap between momentum and equal weight tracks the academic momentum factor closely (loading 0.47, t = 14.7), and the four-factor model leaves no significant alpha. The premium it captures is modest in this universe. With 22 years of data the test could only have reliably detected an edge of about 6.2 pp a year or more, so a +2.0 pp edge cannot be distinguished from luck, and the edge disappears if trading costs exceed about 41 bps per unit traded.

![Growth of $1](outputs/backtest/figures/growth.png)

## Strategy

| Choice | Specification | Reason |
|:--|:--|:--|
| Universe | 102 current large-cap US stocks (approximately the S&P 100) | Liquid enough that a 10 bps cost assumption is defensible |
| Eligibility | Trading on the signal date with at least 12 months of price history | Same rule for the strategy, the benchmark and every robustness variant |
| Signal | Return from month t-12 to month t-1 | Standard academic definition; the most recent month is skipped because short-term returns tend to reverse |
| Portfolio | Top 20 stocks by signal, equally weighted | Fixed before running the backtest |
| Rebalance | Monthly; signal at the last close of the month | |
| Execution | At the close 1 trading day after the signal | The portfolio cannot trade on a price it has just used to decide |
| Costs | 10 bps on every unit of notional traded, both buys and sells | Commission, spread and impact for mega-cap names; sensitivity tested below |
| Primary benchmark | Equal weight across the eligible universe, rebalanced monthly with the same costs | Isolates the effect of the signal from the effect of the universe |
| Secondary benchmark | SPY (total return) | Shows what an investor could have bought instead |
| Risk-free rate | 13-week T-bill, converted from its quoted discount yield to a daily return | Rates ranged from zero to above 5% over the period, so a constant would distort Sharpe ratios |
| Sharpe ratio | Mean daily return in excess of T-bills, divided by its standard deviation, annualised | The usual reporting convention. The 10-stock analysis compares compound growth with a constant 2%, which suits a single buy-and-hold portfolio |

## Is The Edge Real?

|                          | CAGR difference   | Tracking error   | Information ratio   | Months ahead   | t-stat (Newey-West)   | 95% bootstrap interval   |
|:-------------------------|:------------------|:-----------------|:--------------------|:---------------|:----------------------|:-------------------------|
| Momentum vs equal weight | +2.0 pp           | 10.3%            | 0.21                | 58%            | 0.98                  | -2.2 pp to +5.9 pp       |
| Momentum vs SPY          | +6.9 pp           | 9.7%             | 0.67                | 62%            | 3.41                  | +2.6 pp to +10.3 pp      |
| Equal weight vs SPY      | +4.9 pp           | 4.7%             | 0.93                | 65%            | 5.23                  | +2.8 pp to +6.1 pp       |

Inference uses monthly active returns. The t-statistic uses Newey-West standard errors with 3 lags, because active returns are serially correlated: holdings carry over from month to month. The bootstrap resamples 6-month blocks of paired monthly returns, which preserves that dependence and volatility clustering. Both point the same way. The strategy beat equal weight in 58% of months, and the average difference was positive in 83% of bootstrap samples. That is suggestive but well short of the evidence needed to commit capital.

### How much could this test detect?

With a tracking error of 10.3% against equal weight and 21.9 years of data, the smallest annual edge this test detects with 80% power at the 5% level is about 6.2 pp. The measured information ratio of 0.21 would need roughly 89 years of data for its expected t-statistic to reach 1.96, and 182 years to be detected reliably. These figures treat years as independent, so they are optimistic. The test was underpowered from the start. A null result here says the edge is small relative to its volatility, not that it is zero.

### Do the conclusions depend on the inference settings?

| Method                                | Setting         | Result   |
|:--------------------------------------|:----------------|:---------|
| Newey-West t-statistic                | 0 lags          | 1.01     |
| Newey-West t-statistic                | 1 lag           | 0.95     |
| Newey-West t-statistic                | 3 lags          | 0.98     |
| Newey-West t-statistic                | 6 lags          | 0.98     |
| Newey-West t-statistic                | 12 lags         | 1.01     |
| Bootstrap share of samples above zero | 1-month blocks  | 84%      |
| Bootstrap share of samples above zero | 3-month blocks  | 82%      |
| Bootstrap share of samples above zero | 6-month blocks  | 83%      |
| Bootstrap share of samples above zero | 12-month blocks | 84%      |

Across these settings the t-statistic ranges from 0.95 to 1.01 and the bootstrap share from 82% to 84%. The conclusion does not depend on the choice of lag length or block size.

## Does It Behave Like Momentum?

A strategy can beat its benchmark for reasons unrelated to its stated signal. To check that this one captures momentum as the academic literature measures it, monthly returns are regressed on the Carhart four factors from [Kenneth French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html): the market excess return, size (SMB), value (HML) and momentum (UMD). The sample is 2005-01 to 2026-09 (261 months, ending with the latest published factor data). Long-only portfolios are regressed in excess of the library's T-bill rate; the momentum-minus-equal-weight spread is regressed as it is. Newey-West t-statistics with 3 lags are in parentheses.

|                             | Alpha per year   | Market       | Size (SMB)    | Value (HML)   | Momentum (UMD)   | R²    |
|:----------------------------|:-----------------|:-------------|:--------------|:--------------|:-----------------|:------|
| Momentum                    | 4.5% (3.5)       | 1.11 (31.2)  | -0.01 (-0.1)  | 0.02 (0.6)    | 0.38 (11.2)      | 0.858 |
| Equal weight                | 4.5% (7.2)       | 0.96 (49.3)  | -0.10 (-4.3)  | 0.11 (5.1)    | -0.08 (-3.7)     | 0.956 |
| SPY                         | -0.2% (-0.9)     | 0.99 (221.0) | -0.14 (-18.3) | 0.01 (2.0)    | -0.00 (-0.7)     | 0.996 |
| Momentum minus equal weight | 0.1% (0.0)       | 0.15 (4.0)   | 0.09 (2.0)    | -0.09 (-2.2)  | 0.47 (14.7)      | 0.581 |

SPY is included as a check on the data and the method. It shows a market beta of 0.99, an R² of 0.996 and alpha of -0.2% a year, which is what an index fund should look like.

The spread between momentum and equal weight loads on UMD at 0.47 (t = 14.7), and its monthly correlation with UMD is 0.71. The portfolio is therefore capturing the momentum factor, not something else that happens to perform well. A loading below 1 is expected: UMD is a long-short portfolio of all US stocks, while this strategy is long-only within about 100 of the largest. After accounting for factor exposure, the spread's alpha is 0.1% a year (t = 0.04), so the edge over equal weight is accounted for by the published momentum premium, with nothing left over that would point to additional skill. The equal-weight benchmark itself loads -0.08 on UMD (t = -3.7): rebalancing monthly back to equal weights sells recent winners and buys recent losers, a mildly contrarian trade. Part of the spread's UMD loading therefore comes from the benchmark leaning the other way, and a buy-and-hold or cap-weighted benchmark would show a somewhat smaller loading.

The equal-weight portfolio has an unexplained alpha of 4.5% a year (t = 7.2). A passive portfolio of large caps would not normally have alpha. The most likely source is survivorship bias, the return from knowing in advance which companies would become the largest, although factors outside this model, such as profitability, may explain part of it. The momentum portfolio's alpha (4.5%) is about the same, so it comes from the universe rather than the signal.

## Trading Costs

The strategy replaced an average of 4.7 of its 20 holdings each month, a one-way turnover of 304% a year compared with 30% for equal weight. At the base-case cost this reduced the strategy's return by 0.7 pp a year.

| Cost (bps per unit traded)   | Momentum CAGR   | Equal-weight CAGR   | Difference   |
|:-----------------------------|:----------------|:--------------------|:-------------|
| 0                            | 18.2%           | 15.5%               | +2.6 pp      |
| 5                            | 17.8%           | 15.5%               | +2.3 pp      |
| 10                           | 17.4%           | 15.5%               | +2.0 pp      |
| 20                           | 16.7%           | 15.4%               | +1.3 pp      |
| 30                           | 16.0%           | 15.3%               | +0.7 pp      |
| 50                           | 14.6%           | 15.2%               | -0.6 pp      |

![Cost sensitivity](outputs/backtest/figures/cost_sensitivity.png)

The break-even cost of 41 bps is comfortably above realistic costs for the largest US stocks, so costs alone do not eliminate the edge here. In a smaller-cap universe, where spreads and market impact are larger, they could.

## When It Works And When It Fails

| Period                       | Momentum   | Equal weight   | SPY    | Momentum minus equal weight (annualised)   |
|:-----------------------------|:-----------|:---------------|:-------|:-------------------------------------------|
| 2005-2007 pre-crisis         | 87.3%      | 58.5%          | 27.7%  | +6.7 pp                                    |
| 2008-2009 crisis and rebound | -18.4%     | -1.5%          | -20.1% | -8.9 pp                                    |
| 2010-2019 expansion          | 580.6%     | 430.8%         | 252.8% | +3.0 pp                                    |
| 2020-2021 pandemic           | 58.7%      | 58.1%          | 52.3%  | +0.2 pp                                    |
| 2022-2026 rate cycle         | 104.2%     | 77.2%          | 64.4%  | +3.3 pp                                    |

![Calendar-year active return](outputs/backtest/figures/calendar_active_returns.png)

The worst three-month stretch against equal weight was 2009-03 to 2009-05, when momentum lagged by 27.2 percentage points. Going into that period the portfolio held 25% in Health Care, 20% in Consumer Staples and 15% in Communication Services. Its six-month beta going in was 0.82 against 0.97 for equal weight. The strongest sectors in the universe over those months were Financials (85%, where the portfolio held 5%) and Consumer Discretionary (43%, where the portfolio held 5%). This is the pattern known as a momentum crash: after a long decline, the stocks with the best trailing returns are the defensive ones, and when the market turns sharply the beaten-down stocks the strategy does not own lead the recovery.

![Rolling beta](outputs/backtest/figures/rolling_beta.png)

Momentum's market exposure is not a fixed property of the strategy. It inherits the beta of whatever has recently done well: the middle 90% of its six-month beta readings spans 0.71 to 1.56, against 0.74 to 1.07 for equal weight. That makes it vulnerable at sharp turning points. The most recent reading for equal weight is 0.53 (to 2026-11-30); a reading well below 1 means SPY's daily moves are being driven by its largest constituents, which an equal-weight portfolio does not share.

## What The Strategy Is Exposed To

![Sector tilts](outputs/backtest/figures/sector_tilts.png)

On average the strategy was overweight Information Technology by 6.5 pp and underweight Consumer Staples by 4.2 pp. Over the backtest, an equal-weighted basket of the universe's Information Technology stocks compounded at 21.2% a year against 15.9% for all stocks, so the tilt could explain part of the strategy's return. The next section measures how much it actually contributed.

Applying the [risk contribution method](README.md#portfolio-risk--diversification) from the main analysis to the current 20 holdings, using the trailing year of returns: Information Technology accounts for 20% of capital but 45% of estimated volatility, and the three largest risk contributors (INTC, AMD, CAT) account for 41%. An equally weighted portfolio does not have equal risk, the same finding as in the main analysis.

## Stock Selection Or Sector Rotation?

This section was added after the first results showed the Information Technology tilt, so it is a follow-up question rather than part of the test fixed in advance. Moskowitz and Grinblatt (1999) found that much of the momentum effect is industry momentum: winning stocks tend to sit in winning industries. Two tools separate the two sources here.

**Attribution.** Each day's active return against equal weight is split by sector with the Brinson-Fachler method. The *allocation* effect is the portfolio's overweight in a sector times how much that sector beat the whole universe that day; the *selection* effect is the portfolio's weight in a sector times how much its holdings beat that sector's equal-weight return. Summed over sectors, the two add up exactly to the daily active return before costs (a test checks this), so nothing is left unexplained. The effects are arithmetic and before costs, so they do not match the net CAGR differences, which are compounded and after costs.

![Active return attribution](outputs/backtest/figures/attribution.png)

Of the 2.7 pp a year of active return before costs, sector allocation contributed +0.0 pp (t = 0.0) and stock selection +2.7 pp (t = 1.6). The sector tilts were mostly a by-product of ranking stocks rather than a source of return. The Information Technology overweight added +0.4 pp a year through allocation, but positioning in Financials and Utilities cost 0.6 pp, so across all sectors allocation netted out close to zero. The largest selection effect was in Information Technology (+1.1 pp a year): the strategy picked the right stocks within the sector as well as overweighting it.

**Sector-relative momentum.** The second test changes the signal. Each stock is ranked on its 12-1 return minus the average for eligible stocks in its own sector, so a stock ranks highly only if it beat its peers. Everything else (holdings, rebalancing, costs, benchmark) is unchanged.

|                                              | Momentum (headline)   | Sector-relative momentum   |
|:---------------------------------------------|:----------------------|:---------------------------|
| Net CAGR                                     | 17.4%                 | 18.6%                      |
| Net CAGR minus equal weight                  | +2.0 pp               | +3.2 pp                    |
| Newey-West t                                 | 0.98                  | 1.64                       |
| Bootstrap 95% interval                       | -2.2 pp to +5.9 pp    | -0.7 pp to +6.7 pp         |
| Tracking error                               | 10.3%                 | 8.5%                       |
| Sector allocation effect (before costs)      | +0.0 pp (t = 0.0)     | +0.5 pp (t = 1.1)          |
| Stock selection effect (before costs)        | +2.7 pp (t = 1.6)     | +3.1 pp (t = 1.7)          |
| Average sector weight away from equal weight | 32%                   | 19%                        |
| UMD loading of spread                        | 0.47 (t = 14.7)       | 0.40 (t = 11.0)            |
| Four-factor alpha of spread                  | 0.1% (t = 0.0)        | 0.9% (t = 0.9)             |
| One-way turnover per year                    | 304%                  | 285%                       |

Ranking within sectors cut the average sector weight away from equal weight by 41%, and the edge over equal weight was +3.2 pp a year against +2.0 pp for the headline strategy, with lower tracking error. Its t-statistic of 1.64 is higher than the headline's but still below 1.96, and well below the 2.77 needed once the other variants are counted. It was also chosen after seeing the data, which makes it one more test on top of those in the robustness grid.

The two strategies are close relatives. Their monthly spreads over equal weight have a correlation of 0.90, and the sector-relative spread still loads 0.40 on UMD (t = 11.0). The variant is the same momentum bet with less sector concentration, not a separate source of return.

The sector-relative signal has two caveats. It removes sector from the ranking but does not fix sector weights: an equal-weight top-20 portfolio cannot match the benchmark's sector weights exactly. Some sectors are also thin, with three or fewer stocks in the universe: Materials (1), Real Estate (2), Energy (3) and Utilities (3). A peer average over two or three stocks is noisy, and a stock alone in its sector always scores zero.

## Robustness

The headline specification was fixed before running the backtest. The grid below varies the lookback and the number of holdings to check that the result does not depend on that one choice. It was not used to pick the best variant.

![Robustness grid](outputs/backtest/figures/robustness_grid.png)

8 of 9 variants beat equal weight after costs. Averaged over lookbacks, the edge is +5.6 pp with 10 holdings, +1.7 pp with 20 holdings and +0.2 pp with 30 holdings. That is what a genuine ranking signal should produce: the further down the ranking the portfolio reaches, the more it resembles the benchmark. Concentration also raises volatility and stock-specific risk, so the concentrated results lean heavily on a few names.

None of this makes the concentrated variants convincing. 2 of 9 reach |t| ≥ 1.96 on their own, but testing 9 variants raises the chance that one clears that bar by luck. Holding the chance of any false positive at 5% requires |t| above 2.77 (a Bonferroni correction), and 0 of 9 variants clear it. Because the variants are highly correlated this correction is conservative, but even uncorrected the evidence is marginal.

## Bias Controls

### Look-ahead bias
Signals use only closing prices up to and including the signal date, and trades fill 1 trading day later. Tests in `tests/test_backtest.py` check this directly: changing every price after a given date leaves all earlier portfolio decisions unchanged, and a price jump on the execution day is not earned by the incoming position.

### Survivorship bias
The universe is today's largest companies, so it excludes every stock that was large in 2005 and later collapsed, merged or shrank out of the index. This inflates the returns of any long-only portfolio drawn from it. The factor regression above estimates the size of the effect: the passive equal-weight portfolio earns alpha that no standard factor explains.

The effect on the momentum comparison is less clear. Companies that failed usually fell for months beforehand, so momentum would have sold them while equal weight kept holding them; including them would probably help momentum relative to the benchmark. On the other hand, the universe contains companies that are large today because they rose steadily for years, which is exactly what momentum buys. Without point-in-time constituent data (for example from CRSP or Compustat) the net direction cannot be determined, which is a further reason not to rely on the measured edge.

### Data quality
Adjusted prices come from Yahoo Finance via `yfinance`. Every daily move larger than 50% is flagged in `outputs/backtest/data_quality.csv` and must be explained in `universe.py` before the report treats it as reviewed.

| Ticker   | Date       | Daily move   | Review                                                                     |
|:---------|:-----------|:-------------|:---------------------------------------------------------------------------|
| AIG      | 2009-03-16 | 66.0%        | Government-supported insurer during the March 2009 market rebound          |
| AMD      | 2016-04-22 | 52.3%        | First-quarter results and a licensing joint venture announced the same day |
| C        | 2008-11-24 | 57.8%        | US government support package announced on 23 November 2008                |
| MS       | 2008-10-13 | 87.0%        | Mitsubishi UFJ investment completed during the bank-rescue rally           |

Each has a known cause and is kept. Vendor errors are handled explicitly rather than patched with estimated prices: for DHR, the 2016 Fortive spin-off was booked as both a 1.319 split and a $24.56 dividend, inflating earlier adjusted prices, so its history before 2016-07-05 is discarded. The pipeline also checks 17 spin-offs by companies in the universe (listed in `universe.py`), where a missing or doubled adjustment would show up as a jump of roughly the value distributed. For 16 of them the largest daily move within three trading days was at most 7.7%, which is ordinary market noise. The remaining 1 exceeded the 15% threshold: RTX moved 15.3% on 2020-04-06, reviewed as: Market-wide rally three days after the Carrier and Otis spin-off (SPY +6.7%, Boeing +19.5%); the spin-off was adjusted on 3 April.

### Overfitting
One specification, chosen in advance from the academic literature. There is no train/test split because nothing was fitted. Splitting a fixed rule into two periods would only reduce the sample available for testing it. The subperiod table and the robustness grid serve the same purpose of checking stability.

## Limitations

- Survivorship bias, as described above, is the largest limitation and inflates absolute returns.
- One trading cost assumption for all stocks and dates. Real costs were higher in 2008 and are higher for larger trades.
- Taxes and dividend timing are ignored. Dividends are included through adjusted prices.
- The strategy is long-only, so it combines the momentum effect with full market exposure. Academic momentum factors are long-short.
- Nothing neutralises beta, and the sector-relative variant removes sectors from the ranking but does not hold sector weights fixed, so neither strategy is a pure stock-selection bet.
- A cap-weighted benchmark of the same universe would need historical market capitalisations, which free data does not provide.
- 2026 covers January to November.

## Reproducing

```bash
pip install -r requirements.txt && pip install -e . --no-deps
momentum-backtest                 # or: python scripts/run_backtest.py
momentum-backtest --refresh-data  # re-download prices and factors instead of using data/
momentum-backtest --top-n 10 --output-dir outputs/variants/top10   # a variant, kept apart from the headline results
pytest
```

The run writes tables to `outputs/backtest/`, figures to `outputs/backtest/figures/`, and this report. `outputs/backtest/run_metadata.json` records the configuration, the data window, content hashes of the price, rate and factor inputs, and package versions, so a later run can be checked against this one.

| Module | Responsibility |
|:--|:--|
| `universe.py` | Universe, sectors, date window, known data issues, reviewed moves and spin-off checks |
| `data.py` | Download and caching; cleaning of a price panel with staggered listings; data-quality and spin-off checks; Fama-French factors |
| `signals.py` | Rebalance dates, momentum scores, eligibility and target weights |
| `backtest.py` | Daily simulation with execution lag, weight drift and trading costs |
| `evaluation.py` | Performance statistics, Newey-West inference and regressions, block bootstrap, power and break-even cost |
| `study.py` | The study configuration and every computation behind this report; pure given its inputs |
| `report.py` | Renders this report from a study |
| `artifacts.py` | Writes tables, figures and run metadata |
| `cli.py` | Command-line entry point |
