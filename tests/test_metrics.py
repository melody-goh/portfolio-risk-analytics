import numpy as np
import pandas as pd

from portfolio_analytics.data import clean_price_data, data_quality_summary, validate_market_inputs
from portfolio_analytics.metrics import (
    annualised_return,
    ending_weights,
    historical_cvar,
    historical_var,
    max_drawdown,
    portfolio_returns,
    risk_contribution,
    scenario_returns,
)


def test_annualised_return_from_constant_daily_return():
    returns = pd.Series([0.01, 0.01])
    expected = (1.01**2) ** (252 / 2) - 1
    assert np.isclose(annualised_return(returns), expected)


def test_max_drawdown_uses_running_peak():
    returns = pd.Series([0.10, -0.20, 0.05])
    assert np.isclose(max_drawdown(returns), -0.20)


def test_var_and_cvar_positive_loss_convention():
    returns = pd.Series([-0.10, -0.05, 0.00, 0.02, 0.03])
    var_80 = historical_var(returns, 0.80)
    cvar_80 = historical_cvar(returns, 0.80)
    assert var_80 >= 0
    assert cvar_80 >= var_80


def test_portfolio_returns_weighted_aggregation():
    returns = pd.DataFrame({"A": [0.10, 0.00], "B": [0.00, 0.20]})
    weights = pd.Series({"A": 0.25, "B": 0.75})
    result = portfolio_returns(returns, weights)
    expected = pd.Series([0.025, (0.25 * 1.10 + 0.75 * 1.20) / 1.025 - 1], name="portfolio")
    pd.testing.assert_series_equal(result, expected)


def test_risk_contribution_reconciles_to_portfolio_volatility():
    returns = pd.DataFrame(
        {
            "A": [0.01, -0.01, 0.02, -0.02, 0.00],
            "B": [0.02, -0.01, 0.01, -0.01, 0.00],
        }
    )
    weights = pd.Series({"A": 0.5, "B": 0.5})
    contrib = risk_contribution(returns, weights)
    component_sum = contrib["component_volatility_contribution"].sum()
    portfolio_vol = float(np.sqrt(weights.T @ (returns.cov() * 252) @ weights))
    assert np.isclose(component_sum, portfolio_vol)
    assert np.isclose(contrib["risk_contribution_pct"].sum(), 1.0)


def test_ending_weights_reflect_buy_and_hold_drift():
    returns = pd.DataFrame({"A": [1.00, 0.00], "B": [0.00, 0.00]})
    weights = pd.Series({"A": 0.5, "B": 0.5})
    result = ending_weights(returns, weights)
    expected = pd.Series({"A": 2 / 3, "B": 1 / 3}, name="ending_weight")
    pd.testing.assert_series_equal(result, expected)


def test_scenario_returns_use_drifted_start_weights():
    dates = pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-06"])
    asset_returns = pd.DataFrame({"A": [1.00, 0.00, 0.10], "B": [0.00, 0.00, 0.00]}, index=dates)
    benchmark_returns = pd.Series([0.0, 0.0, 0.0], index=dates, name="SPY")
    weights = pd.Series({"A": 0.5, "B": 0.5})
    _, holdings = scenario_returns(asset_returns, benchmark_returns, weights, {"test": ("2021-01-06", "2021-01-06")})

    scenario_weights = holdings.set_index("ticker")["scenario_start_weight"]
    assert np.isclose(scenario_weights["A"], 2 / 3)
    assert np.isclose(scenario_weights["B"], 1 / 3)


def test_market_input_validation_rejects_duplicate_tickers():
    try:
        validate_market_inputs(["AAPL", "aapl"], "2021-01-01", "2021-02-01")
    except ValueError as exc:
        assert "Duplicate tickers" in str(exc)
    else:
        raise AssertionError("Duplicate tickers should raise ValueError")


def test_clean_price_data_reports_missing_values_and_alignment():
    dates = pd.to_datetime(["2021-01-04", "2021-01-05", "2021-01-06"])
    raw_prices = pd.DataFrame(
        {
            "A": [100.0, np.nan, 102.0],
            "B": [50.0, 51.0, 52.0],
            "SPY": [370.0, 371.0, 372.0],
        },
        index=dates,
    )
    prices = clean_price_data(raw_prices, "SPY", expected_tickers=["A", "B", "SPY"], max_missing_ratio=0.40)
    returns = prices.pct_change(fill_method=None).dropna()
    quality = data_quality_summary(raw_prices, prices, returns, ["A", "B", "SPY"], "SPY")
    values = quality.set_index("check")["value"]

    assert values["raw_missing_values"] == 1
    assert values["values_forward_filled"] == 1
    assert values["rows_dropped_after_fill"] == 0
    assert values["price_return_row_reconciliation"] is True
