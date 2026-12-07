"""Renders BACKTEST.md from a Study.

Every number and every factual claim about the results is taken from the Study, so the report
cannot drift from the data. Fixed text is limited to methodology and to notes a person has
reviewed, which live in universe.py.
"""

from __future__ import annotations

import math

import pandas as pd

from portfolio_analytics.formatting import num, pct, signed_pp
from portfolio_analytics.study import EQUAL_WEIGHT, MOMENTUM, SECTOR_RELATIVE, SPREAD, SPY, Study


def build_report(study: Study, figures: str) -> str:
    """figures is the path to the figure directory as seen from the report's location."""
    return "\n\n".join(
        [
            _introduction(study, figures),
            _strategy(study),
            _significance(study),
            _factor_section(study),
            _cost_section(study, figures),
            _regimes(study, figures),
            _exposures(study, figures),
            _sector_attribution(study, figures),
            _robustness(study, figures),
            _bias_controls(study),
            _limitations(study),
            _reproducing(),
        ]
    ) + "\n"


def _net(study: Study) -> pd.DataFrame:
    return study.performance.loc[[MOMENTUM, EQUAL_WEIGHT, SPY]]


def _significance_phrase(t_stat: float) -> str:
    return "statistically significant at the 5% level" if abs(t_stat) >= 1.96 else "not statistically significant at the 5% level"


def _breakeven_phrase(bps: float) -> str:
    if bps == 0:
        return "the strategy trails equal weight even before costs"
    if math.isinf(bps):
        return "the edge survives any cost up to 1,000 bps per unit traded"
    return f"the edge disappears if trading costs exceed about {bps:.0f} bps per unit traded"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _markdown(frame: pd.DataFrame, index: bool = True) -> str:
    return frame.to_markdown(index=index, disable_numparse=True)


def _introduction(study: Study, figures: str) -> str:
    net = _net(study)
    mom_ew = study.relative.loc["Momentum vs equal weight"]
    ew_spy = study.relative.loc["Equal weight vs SPY"]
    loadings = study.factors.set_index(["series", "term"])
    umd, alpha = loadings.loc[(SPREAD, "UMD")], loadings.loc[(SPREAD, "alpha")]
    first, last = study.returns.index.min().date(), study.returns.index.max().date()

    summary = pd.DataFrame(
        {
            "CAGR": net["cagr"].map(pct),
            "Volatility": net["volatility"].map(pct),
            "Sharpe (excess of T-bills)": net["sharpe"].map(num),
            "Max drawdown": net["max_drawdown"].map(pct),
            "Beta to SPY": net["beta_vs_spy"].map(num),
            "One-way turnover per year": net["annual_turnover"].map(lambda x: "n/a" if pd.isna(x) else f"{x:.0%}"),
        }
    ).T

    factor_finding = (
        f"the gap between momentum and equal weight tracks the academic momentum factor closely (loading {umd['coef']:.2f}, t = {umd['t_stat']:.1f})"
        if umd["t_stat"] >= 1.96
        else f"the gap between momentum and equal weight does not load clearly on the academic momentum factor (t = {umd['t_stat']:.1f})"
    )
    alpha_finding = (
        "the four-factor model leaves no significant alpha"
        if abs(alpha["t_stat"]) < 1.96
        else f"{pct(alpha['coef'])} a year remains unexplained by the four-factor model (t = {alpha['t_stat']:.1f})"
    )

    return f"""# Cross-Sectional Momentum Backtest

An extension of the [portfolio risk analysis](README.md). The question here is narrower and harder: **does ranking large-cap US stocks on past returns and holding the strongest add value over simply holding all of them, once trading costs are paid?**

## Result

Over {first} to {last} ({study.years:.1f} years), the momentum portfolio compounded at {pct(net.loc[MOMENTUM, 'cagr'])} a year after costs, against {pct(net.loc[EQUAL_WEIGHT, 'cagr'])} for an equal-weight portfolio of the same stocks and {pct(net.loc[SPY, 'cagr'])} for SPY.

{_markdown(summary)}

The comparison that matters is momentum against equal weight, because both draw on the same stocks on the same dates and pay the same costs. On that comparison the edge is {signed_pp(mom_ew['cagr_difference'])} a year, with a t-statistic of {mom_ew['nw_tstat']:.2f}: {_significance_phrase(mom_ew['nw_tstat'])}. A block bootstrap puts the 95% interval for the annual difference at {signed_pp(mom_ew['bootstrap_ci_low'])} to {signed_pp(mom_ew['bootstrap_ci_high'])}. The strategy also took more risk, with volatility of {pct(net.loc[MOMENTUM, 'volatility'])} against {pct(net.loc[EQUAL_WEIGHT, 'volatility'])}, so the Sharpe ratios are close ({num(net.loc[MOMENTUM, 'sharpe'])} against {num(net.loc[EQUAL_WEIGHT, 'sharpe'])}).

The gap to SPY ({signed_pp(study.relative.loc['Momentum vs SPY', 'cagr_difference'])} a year) should not be read as skill. Most of it is already present in the passive equal-weight portfolio ({signed_pp(ew_spy['cagr_difference'])} a year over SPY), which reflects how the universe was chosen rather than anything the signal did. See [Survivorship bias](#survivorship-bias).

**Conclusion:** the implementation does what it claims: {factor_finding}, and {alpha_finding}. The premium it captures is modest in this universe. With {study.years:.0f} years of data the test could only have reliably detected an edge of about {study.power['minimum_detectable_edge'] * 100:.1f} pp a year or more, so a {signed_pp(mom_ew['cagr_difference'])} edge cannot be distinguished from luck, and {_breakeven_phrase(study.breakeven_bps)}.

![Growth of $1]({figures}/growth.png)"""


def _strategy(study: Study) -> str:
    config = study.config
    spec = config.spec
    return f"""## Strategy

| Choice | Specification | Reason |
|:--|:--|:--|
| Universe | {len(config.universe)} current large-cap US stocks (approximately the S&P 100) | Liquid enough that a {config.cost_bps:g} bps cost assumption is defensible |
| Eligibility | Trading on the signal date with at least {config.min_history_months} months of price history | Same rule for the strategy, the benchmark and every robustness variant |
| Signal | Return from month t-{spec.lookback_months} to month t-{spec.skip_months} | Standard academic definition; the most recent month is skipped because short-term returns tend to reverse |
| Portfolio | Top {spec.top_n} stocks by signal, equally weighted | Fixed before running the backtest |
| Rebalance | Monthly; signal at the last close of the month | |
| Execution | At the close {config.execution_lag} trading day after the signal | The portfolio cannot trade on a price it has just used to decide |
| Costs | {config.cost_bps:g} bps on every unit of notional traded, both buys and sells | Commission, spread and impact for mega-cap names; sensitivity tested below |
| Primary benchmark | Equal weight across the eligible universe, rebalanced monthly with the same costs | Isolates the effect of the signal from the effect of the universe |
| Secondary benchmark | SPY (total return) | Shows what an investor could have bought instead |
| Risk-free rate | 13-week T-bill, converted from its quoted discount yield to a daily return | Rates ranged from zero to above 5% over the period, so a constant would distort Sharpe ratios |
| Sharpe ratio | Mean daily return in excess of T-bills, divided by its standard deviation, annualised | The usual reporting convention. The 10-stock analysis compares compound growth with a constant 2%, which suits a single buy-and-hold portfolio |"""


def _significance(study: Study) -> str:
    table = study.relative
    display = pd.DataFrame(
        {
            "CAGR difference": table["cagr_difference"].map(signed_pp),
            "Tracking error": table["tracking_error"].map(pct),
            "Information ratio": table["information_ratio"].map(num),
            "Months ahead": table["monthly_hit_rate"].map(lambda x: f"{x:.0%}"),
            "t-stat (Newey-West)": table["nw_tstat"].map(num),
            "95% bootstrap interval": [
                f"{signed_pp(lo)} to {signed_pp(hi)}" for lo, hi in zip(table["bootstrap_ci_low"], table["bootstrap_ci_high"], strict=True)
            ],
        },
        index=table.index,
    )
    mom_ew = table.loc["Momentum vs equal weight"]
    power = study.power
    config = study.config

    sensitivity = study.inference.copy()
    sensitivity["result"] = [
        num(value) if method.startswith("Newey") else f"{value:.0%}" for method, value in zip(sensitivity["method"], sensitivity["result"], strict=True)
    ]
    sensitivity.columns = ["Method", "Setting", "Result"]
    nw = study.inference[study.inference["method"].str.startswith("Newey")]["result"]
    boot = study.inference[~study.inference["method"].str.startswith("Newey")]["result"]

    consistent = (nw.abs() < 1.96).all() or (nw.abs() >= 1.96).all()
    robust_reading = (
        "The conclusion does not depend on the choice of lag length or block size."
        if consistent
        else "Significance depends on the dependence assumption, which is itself a reason for caution."
    )
    horizon = (
        f"The measured information ratio of {num(power['information_ratio'])} would need roughly {power['years_to_significance']:.0f} years of data for its "
        f"expected t-statistic to reach 1.96, and {power['years_for_80pct_power']:.0f} years to be detected reliably. These figures treat years as independent, so they are optimistic."
        if math.isfinite(power["years_to_significance"])
        else f"The measured information ratio of {num(power['information_ratio'])} is not positive, so no sample length would make this edge significant."
    )
    power_reading = (
        "The test was underpowered from the start. A null result here says the edge is small relative to its volatility, not that it is zero."
        if power["minimum_detectable_edge"] > abs(mom_ew["mean_annual_active_return"])
        else "The sample is long enough to detect an edge of this size."
    )

    return f"""## Is The Edge Real?

{_markdown(display)}

Inference uses monthly active returns. The t-statistic uses Newey-West standard errors with {config.nw_lags} lags, because active returns are serially correlated: holdings carry over from month to month. The bootstrap resamples {config.block_size}-month blocks of paired monthly returns, which preserves that dependence and volatility clustering. Both point the same way. The strategy beat equal weight in {mom_ew['monthly_hit_rate']:.0%} of months, and the average difference was positive in {mom_ew['bootstrap_prob_positive']:.0%} of bootstrap samples. That is suggestive but well short of the evidence needed to commit capital.

### How much could this test detect?

With a tracking error of {pct(mom_ew['tracking_error'])} against equal weight and {power['sample_years']:.1f} years of data, the smallest annual edge this test detects with 80% power at the 5% level is about {power['minimum_detectable_edge'] * 100:.1f} pp. {horizon} {power_reading}

### Do the conclusions depend on the inference settings?

{_markdown(sensitivity, index=False)}

Across these settings the t-statistic ranges from {nw.min():.2f} to {nw.max():.2f} and the bootstrap share from {boot.min():.0%} to {boot.max():.0%}. {robust_reading}"""


def _factor_section(study: Study) -> str:
    factors = study.factors
    cells = factors.assign(
        cell=[
            f"{pct(coef)} ({t:.1f})" if term == "alpha" else f"{coef:.2f} ({t:.1f})"
            for term, coef, t in zip(factors["term"], factors["coef"], factors["t_stat"], strict=True)
        ]
    )
    table = cells.pivot(index="series", columns="term", values="cell")
    table = table.reindex(index=list(dict.fromkeys(factors["series"])), columns=["alpha", "MKT", "SMB", "HML", "UMD"])
    table.columns = ["Alpha per year", "Market", "Size (SMB)", "Value (HML)", "Momentum (UMD)"]
    table["R²"] = factors.groupby("series")["r_squared"].first().reindex(table.index).map("{:.3f}".format)
    table.index.name = None

    loadings = factors.set_index(["series", "term"])
    spread_alpha, spread_umd = loadings.loc[(SPREAD, "alpha")], loadings.loc[(SPREAD, "UMD")]
    spy_fit = loadings.loc[SPY]
    ew_alpha, mom_alpha = loadings.loc[(EQUAL_WEIGHT, "alpha")], loadings.loc[(MOMENTUM, "alpha")]
    ew_umd = loadings.loc[(EQUAL_WEIGHT, "UMD")]
    n_months = int(factors["n_months"].iloc[0])

    alpha_reading = (
        "the edge over equal weight is accounted for by the published momentum premium, with nothing left over that would point to additional skill"
        if abs(spread_alpha["t_stat"]) < 1.96
        else "part of the edge over equal weight is not explained by the standard factors"
    )
    contrarian = (
        f" The equal-weight benchmark itself loads {ew_umd['coef']:.2f} on UMD (t = {ew_umd['t_stat']:.1f}): rebalancing monthly back to equal weights sells recent winners and buys recent losers, a mildly contrarian trade. Part of the spread's UMD loading therefore comes from the benchmark leaning the other way, and a buy-and-hold or cap-weighted benchmark would show a somewhat smaller loading."
        if ew_umd["coef"] < 0 and ew_umd["t_stat"] <= -1.96
        else ""
    )

    return f"""## Does It Behave Like Momentum?

A strategy can beat its benchmark for reasons unrelated to its stated signal. To check that this one captures momentum as the academic literature measures it, monthly returns are regressed on the Carhart four factors from [Kenneth French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html): the market excess return, size (SMB), value (HML) and momentum (UMD). The sample is {study.factor_months[0]} to {study.factor_months[1]} ({n_months} months, ending with the latest published factor data). Long-only portfolios are regressed in excess of the library's T-bill rate; the momentum-minus-equal-weight spread is regressed as it is. Newey-West t-statistics with {study.config.nw_lags} lags are in parentheses.

{_markdown(table)}

SPY is included as a check on the data and the method. It shows a market beta of {spy_fit.loc['MKT', 'coef']:.2f}, an R² of {spy_fit.loc['MKT', 'r_squared']:.3f} and alpha of {pct(spy_fit.loc['alpha', 'coef'])} a year, which is what an index fund should look like.

The spread between momentum and equal weight loads on UMD at {spread_umd['coef']:.2f} (t = {spread_umd['t_stat']:.1f}), and its monthly correlation with UMD is {study.spread_umd_correlation:.2f}. The portfolio is therefore capturing the momentum factor, not something else that happens to perform well. A loading below 1 is expected: UMD is a long-short portfolio of all US stocks, while this strategy is long-only within about 100 of the largest. After accounting for factor exposure, the spread's alpha is {pct(spread_alpha['coef'])} a year (t = {spread_alpha['t_stat']:.2f}), so {alpha_reading}.{contrarian}

The equal-weight portfolio has an unexplained alpha of {pct(ew_alpha['coef'])} a year (t = {ew_alpha['t_stat']:.1f}). A passive portfolio of large caps would not normally have alpha. The most likely source is survivorship bias, the return from knowing in advance which companies would become the largest, although factors outside this model, such as profitability, may explain part of it. The momentum portfolio's alpha ({pct(mom_alpha['coef'])}) is about the same, so it comes from the universe rather than the signal."""


def _cost_section(study: Study, figures: str) -> str:
    net = _net(study)
    before = study.performance.loc[f"{MOMENTUM} before costs", "cagr"]
    trades = study.momentum.trades.iloc[1:]
    costs = pd.DataFrame(
        {
            "Cost (bps per unit traded)": study.costs["cost_bps"].map("{:g}".format),
            "Momentum CAGR": study.costs["momentum_cagr"].map(pct),
            "Equal-weight CAGR": study.costs["equal_weight_cagr"].map(pct),
            "Difference": study.costs["active_cagr"].map(signed_pp),
        }
    )
    if math.isfinite(study.breakeven_bps) and study.breakeven_bps > 0:
        reading = (
            f"The break-even cost of {study.breakeven_bps:.0f} bps is comfortably above realistic costs for the largest US stocks, "
            "so costs alone do not eliminate the edge here. In a smaller-cap universe, where spreads and market impact are larger, they could."
        )
    else:
        reading = f"Here {_breakeven_phrase(study.breakeven_bps)}."

    return f"""## Trading Costs

The strategy replaced an average of {trades['names_added'].mean():.1f} of its {study.config.spec.top_n} holdings each month, a one-way turnover of {net.loc[MOMENTUM, 'annual_turnover']:.0%} a year compared with {net.loc[EQUAL_WEIGHT, 'annual_turnover']:.0%} for equal weight. At the base-case cost this reduced the strategy's return by {(before - net.loc[MOMENTUM, 'cagr']) * 100:.1f} pp a year.

{_markdown(costs, index=False)}

![Cost sensitivity]({figures}/cost_sensitivity.png)

{reading}"""


def _regimes(study: Study, figures: str) -> str:
    periods = study.periods
    table = pd.DataFrame(
        {
            "Period": periods["period"],
            "Momentum": periods[f"{MOMENTUM}_return"].map(pct),
            "Equal weight": periods[f"{EQUAL_WEIGHT}_return"].map(pct),
            "SPY": periods[f"{SPY}_return"].map(pct),
            "Momentum minus equal weight (annualised)": periods["active_cagr"].map(signed_pp),
        }
    )
    crash = study.crash
    book = crash.book_by_sector.head(3)
    holdings = _join([f"{pct(weight, 0)} in {sector}" for sector, weight in book.items()])
    leaders = crash.sector_returns.head(2)
    leader_text = _join(
        [f"{sector} ({pct(value, 0)}, where the portfolio held {pct(crash.book_by_sector.get(sector, 0.0), 0)})" for sector, value in leaders.items()]
    )
    beta_text = (
        f" Its six-month beta going in was {num(crash.beta_before[MOMENTUM])} against {num(crash.beta_before[EQUAL_WEIGHT])} for equal weight."
        if not crash.beta_before.isna().any()
        else ""
    )
    betas = study.betas
    last_day = study.returns.index.max()

    return f"""## When It Works And When It Fails

{_markdown(table, index=False)}

![Calendar-year active return]({figures}/calendar_active_returns.png)

The worst three-month stretch against equal weight was {crash.start_month} to {crash.end_month}, when momentum lagged by {abs(crash.active_return) * 100:.1f} percentage points. Going into that period the portfolio held {holdings}.{beta_text} The strongest sectors in the universe over those months were {leader_text}. This is the pattern known as a momentum crash: after a long decline, the stocks with the best trailing returns are the defensive ones, and when the market turns sharply the beaten-down stocks the strategy does not own lead the recovery.

![Rolling beta]({figures}/rolling_beta.png)

Momentum's market exposure is not a fixed property of the strategy. It inherits the beta of whatever has recently done well: the middle 90% of its six-month beta readings spans {betas[MOMENTUM].quantile(0.05):.2f} to {betas[MOMENTUM].quantile(0.95):.2f}, against {betas[EQUAL_WEIGHT].quantile(0.05):.2f} to {betas[EQUAL_WEIGHT].quantile(0.95):.2f} for equal weight. That makes it vulnerable at sharp turning points. The most recent reading for equal weight is {betas[EQUAL_WEIGHT].iloc[-1]:.2f} (to {last_day.date()}); a reading well below 1 means SPY's daily moves are being driven by its largest constituents, which an equal-weight portfolio does not share."""


def _exposures(study: Study, figures: str) -> str:
    tilts = study.sector_tilts["average_active_weight"]
    over, under = tilts.idxmax(), tilts.idxmin()
    sector_cagr = study.sector_cagr
    risk = study.latest_sector_risk
    top_risk_sector = risk.index[0]
    holdings = study.latest_holdings
    over_reading = (
        f"Over the backtest, an equal-weighted basket of the universe's {over} stocks compounded at {pct(sector_cagr[over])} a year against {pct(sector_cagr['All stocks'])} for all stocks"
    )
    return f"""## What The Strategy Is Exposed To

![Sector tilts]({figures}/sector_tilts.png)

On average the strategy was overweight {over} by {tilts[over] * 100:.1f} pp and underweight {under} by {abs(tilts[under]) * 100:.1f} pp. {over_reading}, so the tilt could explain part of the strategy's return. The next section measures how much it actually contributed.

Applying the [risk contribution method](README.md#portfolio-risk--diversification) from the main analysis to the current {study.config.spec.top_n} holdings, using the trailing year of returns: {top_risk_sector} accounts for {pct(risk.loc[top_risk_sector, 'weight'], 0)} of capital but {pct(risk.loc[top_risk_sector, 'risk_contribution_pct'], 0)} of estimated volatility, and the three largest risk contributors ({', '.join(holdings.index[:3])}) account for {pct(holdings['risk_contribution_pct'].iloc[:3].sum(), 0)}. An equally weighted portfolio does not have equal risk, the same finding as in the main analysis."""


def _sector_attribution(study: Study, figures: str) -> str:
    comparison = study.sector_comparison
    headline, relative = comparison.loc[MOMENTUM], comparison.loc[SECTOR_RELATIVE]
    by_sector = study.attribution_by_sector
    over = study.sector_tilts["average_active_weight"].idxmax()
    total = headline["allocation_effect"] + headline["selection_effect"]
    losers = by_sector["allocation"].nsmallest(2)
    best_picks = by_sector["selection"].idxmax()
    picks_note = ": the strategy picked the right stocks within the sector as well as overweighting it" if best_picks == over else ""

    if abs(headline["allocation_effect"]) < 0.25 * abs(total):
        allocation_reading = (
            f"The sector tilts were mostly a by-product of ranking stocks rather than a source of return. The {over} overweight added "
            f"{signed_pp(by_sector.loc[over, 'allocation'])} a year through allocation, but positioning in {_join(list(losers.index))} cost "
            f"{abs(losers.sum()) * 100:.1f} pp, so across all sectors allocation netted out close to zero."
        )
    else:
        allocation_reading = "Sector allocation accounts for a material share of the edge, so the headline result is partly a sector-rotation strategy."

    sizes = pd.Series(dict(study.config.universe)).value_counts()
    thin = sizes[sizes <= 3].sort_values()
    thin_text = (
        f" Some sectors are also thin, with three or fewer stocks in the universe: {_join([f'{sector} ({count})' for sector, count in thin.items()])}. "
        "A peer average over two or three stocks is noisy, and a stock alone in its sector always scores zero."
        if len(thin)
        else ""
    )
    if headline["sector_deviation"] > 0:
        deviation_change = 1 - relative["sector_deviation"] / headline["sector_deviation"]
    else:
        deviation_change = 0.0
    beats_bonferroni = abs(relative["nw_tstat"]) > study.bonferroni_t
    if beats_bonferroni:
        relative_evidence = f"Its t-statistic of {relative['nw_tstat']:.2f} clears even the {study.bonferroni_t:.2f} threshold used for the robustness grid."
    elif abs(relative["nw_tstat"]) >= 1.96:
        relative_evidence = (
            f"Its t-statistic of {relative['nw_tstat']:.2f} passes 1.96 but not the {study.bonferroni_t:.2f} needed once the other variants are counted, so it is not convincing on its own."
        )
    else:
        relative_evidence = (
            f"Its t-statistic of {relative['nw_tstat']:.2f} is higher than the headline's but still below 1.96, and well below the {study.bonferroni_t:.2f} "
            f"needed once the other variants are counted."
        )

    table = pd.DataFrame(
        {
            "Net CAGR": comparison["cagr"].map(pct),
            "Net CAGR minus equal weight": comparison["cagr_difference"].map(signed_pp),
            "Newey-West t": comparison["nw_tstat"].map(num),
            "Bootstrap 95% interval": [f"{signed_pp(lo)} to {signed_pp(hi)}" for lo, hi in zip(comparison["bootstrap_ci_low"], comparison["bootstrap_ci_high"], strict=True)],
            "Tracking error": comparison["tracking_error"].map(pct),
            "Sector allocation effect (before costs)": [f"{signed_pp(v)} (t = {t:.1f})" for v, t in zip(comparison["allocation_effect"], comparison["allocation_tstat"], strict=True)],
            "Stock selection effect (before costs)": [f"{signed_pp(v)} (t = {t:.1f})" for v, t in zip(comparison["selection_effect"], comparison["selection_tstat"], strict=True)],
            "Average sector weight away from equal weight": comparison["sector_deviation"].map(lambda x: pct(x, 0)),
            "UMD loading of spread": [f"{v:.2f} (t = {t:.1f})" for v, t in zip(comparison["umd_loading"], comparison["umd_tstat"], strict=True)],
            "Four-factor alpha of spread": [f"{pct(v)} (t = {t:.1f})" for v, t in zip(comparison["alpha"], comparison["alpha_tstat"], strict=True)],
            "One-way turnover per year": comparison["annual_turnover"].map(lambda x: f"{x:.0%}"),
        }
    ).T

    return f"""## Stock Selection Or Sector Rotation?

This section was added after the first results showed the {over} tilt, so it is a follow-up question rather than part of the test fixed in advance. Moskowitz and Grinblatt (1999) found that much of the momentum effect is industry momentum: winning stocks tend to sit in winning industries. Two tools separate the two sources here.

**Attribution.** Each day's active return against equal weight is split by sector with the Brinson-Fachler method. The *allocation* effect is the portfolio's overweight in a sector times how much that sector beat the whole universe that day; the *selection* effect is the portfolio's weight in a sector times how much its holdings beat that sector's equal-weight return. Summed over sectors, the two add up exactly to the daily active return before costs (a test checks this), so nothing is left unexplained. The effects are arithmetic and before costs, so they do not match the net CAGR differences, which are compounded and after costs.

![Active return attribution]({figures}/attribution.png)

Of the {total * 100:.1f} pp a year of active return before costs, sector allocation contributed {signed_pp(headline['allocation_effect'])} (t = {headline['allocation_tstat']:.1f}) and stock selection {signed_pp(headline['selection_effect'])} (t = {headline['selection_tstat']:.1f}). {allocation_reading} The largest selection effect was in {best_picks} ({signed_pp(by_sector.loc[best_picks, 'selection'])} a year){picks_note}.

**Sector-relative momentum.** The second test changes the signal. Each stock is ranked on its {study.config.spec.lookback_months}-{study.config.spec.skip_months} return minus the average for eligible stocks in its own sector, so a stock ranks highly only if it beat its peers. Everything else (holdings, rebalancing, costs, benchmark) is unchanged.

{_markdown(table.rename(columns={MOMENTUM: f"{MOMENTUM} (headline)"}))}

Ranking within sectors cut the average sector weight away from equal weight by {deviation_change:.0%}, and the edge over equal weight was {signed_pp(relative['cagr_difference'])} a year against {signed_pp(headline['cagr_difference'])} for the headline strategy, with lower tracking error. {relative_evidence} It was also chosen after seeing the data, which makes it one more test on top of those in the robustness grid.

The two strategies are close relatives. Their monthly spreads over equal weight have a correlation of {study.spread_correlation:.2f}, and the sector-relative spread still loads {relative['umd_loading']:.2f} on UMD (t = {relative['umd_tstat']:.1f}). The variant is the same momentum bet with less sector concentration, not a separate source of return.

The sector-relative signal has two caveats. It removes sector from the ranking but does not fix sector weights: an equal-weight top-{study.config.spec.top_n} portfolio cannot match the benchmark's sector weights exactly.{thin_text}"""


def _robustness(study: Study, figures: str) -> str:
    grid = study.robustness
    by_size = grid.groupby("top_n")["active_cagr_vs_equal_weight"].mean()
    passing = int((grid["nw_tstat"].abs() > study.bonferroni_t).sum())
    nominal = int((grid["nw_tstat"].abs() >= 1.96).sum())
    sizes = _join([f"{signed_pp(value)} with {size} holdings" for size, value in by_size.items()])
    pattern = (
        "That is what a genuine ranking signal should produce: the further down the ranking the portfolio reaches, the more it resembles the benchmark. Concentration also raises volatility and stock-specific risk, so the concentrated results lean heavily on a few names."
        if by_size.is_monotonic_decreasing
        else "There is no consistent pattern across portfolio sizes, which weakens the case for a genuine ranking signal."
    )
    return f"""## Robustness

The headline specification was fixed before running the backtest. The grid below varies the lookback and the number of holdings to check that the result does not depend on that one choice. It was not used to pick the best variant.

![Robustness grid]({figures}/robustness_grid.png)

{int((grid['active_cagr_vs_equal_weight'] > 0).sum())} of {len(grid)} variants beat equal weight after costs. Averaged over lookbacks, the edge is {sizes}. {pattern}

None of this makes the concentrated variants convincing. {nominal} of {len(grid)} reach |t| ≥ 1.96 on their own, but testing {len(grid)} variants raises the chance that one clears that bar by luck. Holding the chance of any false positive at 5% requires |t| above {study.bonferroni_t:.2f} (a Bonferroni correction), and {passing} of {len(grid)} variants clear it. Because the variants are highly correlated this correction is conservative, but even uncorrected the evidence is marginal."""


def _bias_controls(study: Study) -> str:
    config = study.config
    flagged = study.quality[study.quality["flagged_for_review"]]
    flagged_table = pd.DataFrame(
        {
            "Ticker": flagged["ticker"],
            "Date": flagged["largest_move_date"],
            "Daily move": flagged["largest_daily_move"].map(pct),
            "Review": flagged["review_note"].replace("", "**Not yet reviewed**"),
        }
    )
    unreviewed = len(study.unreviewed_moves)
    review_status = (
        "Each has a known cause and is kept."
        if unreviewed == 0
        else f"**{unreviewed} flagged move(s) have not been reviewed**; results should not be relied on until they are."
    )
    spinoffs = study.spinoffs
    spinoff_text = ""
    if not spinoffs.empty:
        suspicious = spinoffs[spinoffs["suspicious"]]
        quiet = spinoffs[~spinoffs["suspicious"]]
        explained = "; ".join(
            f"{row.ticker} moved {pct(row.largest_move)} on {row.largest_move_date}, reviewed as: {row.review_note or '**not yet reviewed**'}"
            for row in suspicious.itertuples()
        )
        spinoff_text = (
            f"The pipeline also checks {len(spinoffs)} spin-offs by companies in the universe (listed in `universe.py`), where a missing or doubled adjustment "
            f"would show up as a jump of roughly the value distributed. For {len(quiet)} of them the largest daily move within three trading days was at most "
            f"{pct(quiet['largest_move'].abs().max())}, which is ordinary market noise. "
            + (f"The remaining {len(suspicious)} exceeded the 15% threshold: {explained}." if len(suspicious) else "None exceeded the 15% threshold.")
        )
    known = "; ".join(
        f"for {ticker}, {reason}, so its history before {first_date} is discarded"
        for ticker, (first_date, reason) in config.known_data_issues.items()
    )
    known_text = f" Vendor errors are handled explicitly rather than patched with estimated prices: {known}." if known else ""

    return f"""## Bias Controls

### Look-ahead bias
Signals use only closing prices up to and including the signal date, and trades fill {config.execution_lag} trading day later. Tests in `tests/test_backtest.py` check this directly: changing every price after a given date leaves all earlier portfolio decisions unchanged, and a price jump on the execution day is not earned by the incoming position.

### Survivorship bias
The universe is today's largest companies, so it excludes every stock that was large in 2005 and later collapsed, merged or shrank out of the index. This inflates the returns of any long-only portfolio drawn from it. The factor regression above estimates the size of the effect: the passive equal-weight portfolio earns alpha that no standard factor explains.

The effect on the momentum comparison is less clear. Companies that failed usually fell for months beforehand, so momentum would have sold them while equal weight kept holding them; including them would probably help momentum relative to the benchmark. On the other hand, the universe contains companies that are large today because they rose steadily for years, which is exactly what momentum buys. Without point-in-time constituent data (for example from CRSP or Compustat) the net direction cannot be determined, which is a further reason not to rely on the measured edge.

### Data quality
Adjusted prices come from Yahoo Finance via `yfinance`. Every daily move larger than {config.move_threshold:.0%} is flagged in `outputs/backtest/data_quality.csv` and must be explained in `universe.py` before the report treats it as reviewed.

{_markdown(flagged_table, index=False)}

{review_status}{known_text} {spinoff_text}

### Overfitting
One specification, chosen in advance from the academic literature. There is no train/test split because nothing was fitted. Splitting a fixed rule into two periods would only reduce the sample available for testing it. The subperiod table and the robustness grid serve the same purpose of checking stability."""


def _limitations(study: Study) -> str:
    last_day = study.returns.index.max()
    partial = f"\n- {last_day.year} covers January to {last_day:%B}." if last_day.month != 12 else ""
    return f"""## Limitations

- Survivorship bias, as described above, is the largest limitation and inflates absolute returns.
- One trading cost assumption for all stocks and dates. Real costs were higher in 2008 and are higher for larger trades.
- Taxes and dividend timing are ignored. Dividends are included through adjusted prices.
- The strategy is long-only, so it combines the momentum effect with full market exposure. Academic momentum factors are long-short.
- Nothing neutralises beta, and the sector-relative variant removes sectors from the ranking but does not hold sector weights fixed, so neither strategy is a pure stock-selection bet.
- A cap-weighted benchmark of the same universe would need historical market capitalisations, which free data does not provide.{partial}"""


def _reproducing() -> str:
    return """## Reproducing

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
| `cli.py` | Command-line entry point |"""
