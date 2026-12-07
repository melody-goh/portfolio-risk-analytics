import numpy as np
import pandas as pd
import pytest

from portfolio_analytics.backtest import run_backtest
from portfolio_analytics.data import clean_panel_prices, parse_french_monthly
from portfolio_analytics.evaluation import (
    breakeven_cost_bps,
    circular_block_bootstrap,
    daily_risk_free,
    newey_west_tstat,
    ols_newey_west,
)
from portfolio_analytics.metrics import annualised_return
from portfolio_analytics.signals import (
    MomentumSpec,
    eligible_universe,
    equal_weights_of,
    momentum_scores,
    month_end_dates,
    sector_relative_scores,
    top_n_equal_weights,
)


def random_prices(n_days: int = 600, n_assets: int = 6, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2020-01-01", periods=n_days)
    returns = rng.normal(0.0004, 0.015, size=(n_days, n_assets))
    columns = [f"S{i}" for i in range(n_assets)]
    return pd.DataFrame(100 * np.cumprod(1 + returns, axis=0), index=index, columns=columns)


def two_asset_returns(n_days: int = 6) -> pd.DataFrame:
    index = pd.bdate_range("2021-01-04", periods=n_days)
    return pd.DataFrame(0.0, index=index, columns=["A", "B"])


def test_month_end_dates_are_last_trading_day_in_each_month():
    index = pd.DatetimeIndex(["2021-01-28", "2021-01-29", "2021-02-01", "2021-02-26"])
    assert list(month_end_dates(index)) == [pd.Timestamp("2021-01-29"), pd.Timestamp("2021-02-26")]


def test_momentum_measures_t12_to_t1_and_skips_latest_month():
    dates = month_end_dates(pd.bdate_range("2020-01-01", "2021-03-31"))
    prices = pd.DataFrame({"A": np.arange(1.0, len(dates) + 1)}, index=dates)
    scores = momentum_scores(prices, dates, lookback_months=12, skip_months=1)
    t = dates[13]
    expected = prices.loc[dates[12], "A"] / prices.loc[dates[1], "A"] - 1
    assert np.isclose(scores.loc[t, "A"], expected)
    assert scores.loc[dates[:12]].isna().all().all()


def test_targets_are_unchanged_when_future_prices_change():
    prices = random_prices()
    dates = month_end_dates(prices.index)
    cutoff = dates[18]

    def targets(panel: pd.DataFrame) -> pd.DataFrame:
        scores = momentum_scores(panel, dates)
        return top_n_equal_weights(scores, eligible_universe(panel, dates), top_n=2)

    shocked = prices.copy()
    shocked.loc[shocked.index > cutoff] *= np.linspace(0.2, 5.0, shocked.shape[1])
    pd.testing.assert_frame_equal(targets(prices).loc[:cutoff], targets(shocked).loc[:cutoff])
    assert not targets(prices).loc[cutoff:].iloc[1:].equals(targets(shocked).loc[cutoff:].iloc[1:])


def test_late_listing_is_ineligible_until_it_has_twelve_months_of_history():
    prices = random_prices(n_days=520, n_assets=3)
    listing = prices.index[200]
    prices.loc[: listing - pd.Timedelta(days=1), "S2"] = np.nan
    dates = month_end_dates(prices.index)
    eligible = eligible_universe(prices, dates)["S2"]
    first_eligible = eligible[eligible].index[0]
    assert first_eligible >= listing + pd.DateOffset(months=12)
    assert (first_eligible - listing).days < 400


def test_top_n_picks_highest_scores_and_skips_dates_without_enough_stocks():
    dates = pd.DatetimeIndex(["2021-01-29", "2021-02-26"])
    scores = pd.DataFrame({"A": [0.1, 0.3], "B": [0.5, np.nan], "C": [0.2, np.nan]}, index=dates)
    weights = top_n_equal_weights(scores, scores.notna(), top_n=2)
    assert list(weights.index) == [dates[0]]
    assert weights.loc[dates[0]].to_dict() == {"A": 0.0, "B": 0.5, "C": 0.5}


def test_sector_relative_scores_subtract_the_average_of_eligible_peers():
    index = pd.to_datetime(["2021-01-29"])
    scores = pd.DataFrame({"A": [0.30], "B": [0.10], "C": [0.50], "D": [0.20], "E": [0.40]}, index=index)
    eligible = pd.DataFrame({"A": [True], "B": [True], "C": [False], "D": [True], "E": [True]}, index=index)
    sectors = {"A": "Tech", "B": "Tech", "C": "Tech", "D": "Energy", "E": "Utilities"}

    relative = sector_relative_scores(scores, eligible, sectors).iloc[0]

    assert relative["A"] == pytest.approx(0.10)
    assert relative["B"] == pytest.approx(-0.10)
    assert np.isnan(relative["C"])
    assert relative["D"] == 0 and relative["E"] == 0


def test_sector_relative_spec_requires_sector_labels():
    prices = random_prices()
    dates = month_end_dates(prices.index)
    eligible = eligible_universe(prices, dates, min_history_months=12)
    with pytest.raises(ValueError, match="sector"):
        MomentumSpec(top_n=2, sector_relative=True).target_weights(prices, dates, eligible)


def test_equal_weights_spread_across_eligible_names():
    eligible = pd.DataFrame({"A": [True, True], "B": [True, False]}, index=pd.bdate_range("2021-01-01", periods=2))
    weights = equal_weights_of(eligible)
    assert weights.iloc[0].tolist() == [0.5, 0.5]
    assert weights.iloc[1].tolist() == [1.0, 0.0]


def test_execution_lag_excludes_returns_before_the_trade_is_filled():
    returns = two_asset_returns()
    signal = returns.index[1]
    returns.loc[returns.index[2], "A"] = 1.00
    returns.loc[returns.index[3], "A"] = 0.10
    targets = pd.DataFrame({"A": [1.0], "B": [0.0]}, index=[signal])

    result = run_backtest(returns, targets, cost_bps=0.0, execution_lag=1)

    assert result.gross_returns.index[0] == returns.index[2]
    assert result.gross_returns.iloc[0] == 0.0
    assert np.isclose(result.gross_returns.iloc[1], 0.10)


def test_initial_purchase_is_charged_on_full_notional():
    returns = two_asset_returns()
    targets = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=[returns.index[0]])
    result = run_backtest(returns, targets, cost_bps=10.0, execution_lag=0)
    assert np.isclose(result.returns.iloc[0], -0.001)
    assert np.isclose(result.trades.loc[0, "turnover"], 0.5)


def test_weights_drift_with_returns_between_rebalances():
    returns = two_asset_returns()
    returns.loc[returns.index[1], "A"] = 1.00
    targets = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=[returns.index[0]])
    result = run_backtest(returns, targets, cost_bps=0.0, execution_lag=0)
    assert np.isclose(result.gross_returns.iloc[1], 0.5)
    assert np.allclose(result.weights.iloc[1], [2 / 3, 1 / 3])


def test_switching_holdings_is_full_one_way_turnover():
    returns = two_asset_returns()
    targets = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=returns.index[[0, 2]])
    result = run_backtest(returns, targets, cost_bps=20.0, execution_lag=0)
    switch = result.trades.iloc[1]
    assert switch["traded_notional"] == 2.0
    assert switch["turnover"] == 1.0
    assert (switch["names_added"], switch["names_removed"]) == (1, 1)
    assert np.isclose(result.returns.loc[returns.index[2]], -0.004)


def test_net_returns_at_any_cost_match_a_rerun_at_that_cost():
    prices = random_prices()
    dates = month_end_dates(prices.index)
    targets = top_n_equal_weights(momentum_scores(prices, dates), eligible_universe(prices, dates), top_n=2)
    returns = prices.pct_change(fill_method=None)
    base = run_backtest(returns, targets, cost_bps=0.0)
    rerun = run_backtest(returns, targets, cost_bps=35.0)
    pd.testing.assert_series_equal(base.net_returns(35.0), rerun.returns)


def test_backtest_refuses_to_hold_a_position_without_a_return():
    returns = two_asset_returns()
    returns.loc[returns.index[2], "A"] = np.nan
    targets = pd.DataFrame({"A": [1.0], "B": [0.0]}, index=[returns.index[0]])
    with pytest.raises(ValueError, match="held positions"):
        run_backtest(returns, targets, execution_lag=0)


def test_backtest_ignores_missing_returns_for_stocks_not_held():
    returns = two_asset_returns()
    returns["B"] = np.nan
    targets = pd.DataFrame({"A": [1.0], "B": [0.0]}, index=[returns.index[0]])
    result = run_backtest(returns, targets, execution_lag=0)
    assert result.gross_returns.notna().all()


def test_breakeven_cost_equalises_net_cagr():
    index = pd.bdate_range("2021-01-01", periods=260)
    returns = pd.DataFrame({"A": 0.0006, "C": 0.0006, "B": 0.0004}, index=index)
    month_ends = month_end_dates(index)[:10]
    switching = pd.DataFrame(
        {"A": [1.0, 0.0] * 5, "C": [0.0, 1.0] * 5, "B": 0.0},
        index=month_ends,
    )
    holding_b = pd.DataFrame({"A": 0.0, "C": 0.0, "B": 1.0}, index=month_ends)
    strategy = run_backtest(returns, switching, cost_bps=0.0)
    benchmark = run_backtest(returns, holding_b, cost_bps=0.0)

    bps = breakeven_cost_bps(strategy, benchmark)

    assert 0 < bps < 1_000
    assert np.isclose(
        annualised_return(strategy.net_returns(bps)),
        annualised_return(benchmark.net_returns(bps)),
        atol=1e-6,
    )
    assert breakeven_cost_bps(benchmark, strategy) == 0.0


def test_newey_west_with_no_lags_matches_iid_tstat():
    values = np.array([0.02, -0.01, 0.03, 0.00, 0.01, -0.02])
    expected = values.mean() / (values.std(ddof=0) / np.sqrt(len(values)))
    assert np.isclose(newey_west_tstat(values, lags=0), expected)


def test_newey_west_shrinks_tstat_for_positively_autocorrelated_series():
    values = np.repeat([0.03, -0.01, 0.02, 0.01], 3)
    assert abs(newey_west_tstat(values, lags=3)) < abs(newey_west_tstat(values, lags=0))


def test_bootstrap_is_reproducible_for_a_given_seed():
    data = pd.DataFrame({"x": np.arange(24.0)})
    first = circular_block_bootstrap(data, lambda f: f["x"].mean(), block_size=4, n_samples=50, seed=3)
    second = circular_block_bootstrap(data, lambda f: f["x"].mean(), block_size=4, n_samples=50, seed=3)
    assert np.array_equal(first, second)


def test_daily_risk_free_converts_discount_yield_to_effective_return():
    index = pd.bdate_range("2021-01-04", periods=252)
    quotes = pd.Series([5.0], index=[pd.Timestamp("2020-12-31")])
    daily = daily_risk_free(quotes, index)
    price = 1 - 0.05 * 91 / 360
    effective_annual = (1 / price) ** (365 / 91) - 1
    assert np.isclose((1 + daily).prod() - 1, effective_annual)
    assert effective_annual > 0.05


def test_clean_panel_keeps_late_listings_and_applies_history_cutoffs():
    index = pd.bdate_range("2021-01-04", periods=5)
    raw = pd.DataFrame(
        {
            "A": [10.0, 11.0, np.nan, 12.0, 13.0],
            "NEW": [np.nan, np.nan, 5.0, 5.5, 6.0],
            "BAD": [1.0, 1.0, 9.0, 9.1, 9.2],
            "SPY": [100.0, 101.0, 102.0, 103.0, 104.0],
        },
        index=index,
    )
    cleaned = clean_panel_prices(raw, required=["SPY"], history_cutoffs={"BAD": "2021-01-06"})
    assert len(cleaned) == 5
    assert cleaned["A"].iloc[2] == 11.0
    assert cleaned["NEW"].iloc[:2].isna().all()
    assert cleaned["BAD"].first_valid_index() == index[2]


def test_clean_panel_rejects_tickers_with_no_data():
    raw = pd.DataFrame({"A": [1.0, 2.0], "GONE": [np.nan, np.nan], "SPY": [1.0, 1.0]})
    with pytest.raises(ValueError, match="GONE"):
        clean_panel_prices(raw, required=["SPY"])


def test_regression_on_constant_matches_newey_west_mean_tstat():
    rng = np.random.default_rng(1)
    values = pd.Series(rng.normal(0.01, 0.05, 120))
    fit = ols_newey_west(values, pd.DataFrame(index=values.index), lags=3)
    assert np.isclose(fit.coefficients.loc["alpha", "t_stat"], newey_west_tstat(values, lags=3))


def test_regression_recovers_known_loadings():
    rng = np.random.default_rng(2)
    factors = pd.DataFrame(rng.normal(0, 0.04, size=(240, 2)), columns=["MKT", "UMD"])
    target = 0.002 + 1.1 * factors["MKT"] + 0.4 * factors["UMD"] + rng.normal(0, 1e-4, 240)
    fit = ols_newey_west(target, factors, lags=3)
    assert np.allclose(fit.coefficients["coef"], [0.002, 1.1, 0.4], atol=1e-3)
    assert fit.r_squared > 0.99


def test_parse_french_monthly_keeps_monthly_table_only():
    text = (
        "This file was created using the CRSP database.\n\n"
        ",Mkt-RF,SMB,HML,RF\n"
        "202401,   4.00,  -1.00,  -99.99,   0.40\n"
        "202402,   2.00,   0.50,   1.00,   0.40\n\n"
        " Annual Factors: January-December \n"
        ",Mkt-RF,SMB,HML,RF\n"
        "2024,  20.00,   1.00,   2.00,   5.00\n"
    )
    table = parse_french_monthly(text)
    assert list(table.index) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    assert list(table.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert np.isclose(table.loc["2024-01-31", "Mkt-RF"], 0.04)
    assert np.isnan(table.loc["2024-01-31", "HML"])
