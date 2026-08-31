import numpy as np
import pandas as pd

from src.metrics import (
    annualised_return,
    historical_cvar,
    historical_var,
    max_drawdown,
    portfolio_returns,
    risk_contribution,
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
