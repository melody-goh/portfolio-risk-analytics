import numpy as np
import pandas as pd
import pytest

from portfolio_analytics.data import cache_covers, spinoff_adjustment_check
from portfolio_analytics.evaluation import (
    active_sector_deviation,
    bonferroni_critical_value,
    brinson_attribution,
    equal_weight_group_returns,
    minimum_detectable_edge,
    years_to_detect,
)


def test_power_calculations_are_mutually_consistent():
    tracking_error, information_ratio = 0.10, 0.2
    years = years_to_detect(information_ratio, power=0.8)
    assert np.isclose(minimum_detectable_edge(tracking_error, years, power=0.8), information_ratio * tracking_error)


def test_years_to_significance_at_half_power_is_where_expected_t_reaches_critical_value():
    years = years_to_detect(0.5, power=0.5)
    assert np.isclose(0.5 * np.sqrt(years), 1.959964, atol=1e-5)


def test_bonferroni_threshold_rises_with_number_of_tests():
    assert np.isclose(bonferroni_critical_value(1), 1.959964, atol=1e-5)
    assert bonferroni_critical_value(9) > 2.7


def test_group_returns_average_only_stocks_that_are_trading():
    returns = pd.DataFrame({"A": [0.02, 0.04], "B": [np.nan, 0.00], "C": [0.01, 0.01]})
    grouped = equal_weight_group_returns(returns, {"A": "Tech", "B": "Tech", "C": "Energy"})
    assert grouped["Tech"].tolist() == pytest.approx([0.02, 0.02])
    assert grouped["Energy"].tolist() == pytest.approx([0.01, 0.01])


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("2021-01-01", "2021-06-01", True),
        ("2020-06-01", "2021-06-01", False),
        ("2021-01-01", "2021-12-01", False),
        ("2021-01-01", None, True),
    ],
)
def test_cache_is_reused_only_when_it_covers_the_requested_window(start, end, expected):
    cached = pd.DataFrame({"A": 1.0, "B": 2.0}, index=pd.bdate_range("2021-01-04", "2021-05-31"))
    assert cache_covers(cached, ["A", "B"], start, end) is expected


def test_cache_with_missing_ticker_is_not_reused():
    cached = pd.DataFrame({"A": 1.0}, index=pd.bdate_range("2021-01-04", "2021-05-31"))
    assert not cache_covers(cached, ["A", "B"], "2021-01-01", None)


def test_spinoff_check_flags_a_missing_adjustment():
    index = pd.bdate_range("2023-01-02", periods=10)
    prices = pd.DataFrame({"CLEAN": 100.0, "BROKEN": 100.0}, index=index)
    prices.loc[index[5]:, "BROKEN"] = 70.0
    checks = spinoff_adjustment_check(prices, [("CLEAN", "2023-01-09", "X"), ("BROKEN", "2023-01-09", "Y")]).set_index("ticker")
    assert not checks.loc["CLEAN", "suspicious"]
    assert checks.loc["BROKEN", "suspicious"]
    assert np.isclose(checks.loc["BROKEN", "largest_move"], -0.30)


SECTORS = {"A": "Tech", "B": "Tech", "C": "Energy", "D": "Energy", "E": "Utilities"}


def random_weights(rng: np.random.Generator, index: pd.DatetimeIndex, columns: list[str]) -> pd.DataFrame:
    raw = pd.DataFrame(rng.uniform(size=(len(index), len(columns))), index=index, columns=columns)
    return raw.div(raw.sum(axis=1), axis=0)


def test_brinson_effects_add_up_to_daily_active_return():
    rng = np.random.default_rng(3)
    index = pd.bdate_range("2022-01-03", periods=40)
    returns = pd.DataFrame(rng.normal(0, 0.02, size=(40, 5)), index=index, columns=list(SECTORS))
    benchmark = random_weights(rng, index, list(SECTORS))
    portfolio = random_weights(rng, index, ["A", "C", "D"]).reindex(columns=list(SECTORS), fill_value=0.0)

    effects = brinson_attribution(portfolio, benchmark, returns, SECTORS)
    active = ((portfolio - benchmark).shift(1) * returns).sum(axis=1).iloc[1:]

    assert np.allclose(effects.sum(axis=1), active, atol=1e-12)
    assert (effects[("selection", "Utilities")] == 0).all()


def test_brinson_splits_a_pure_sector_bet_into_allocation_only():
    index = pd.bdate_range("2022-01-03", periods=3)
    returns = pd.DataFrame({"A": 0.02, "B": 0.02, "C": 0.0, "D": 0.0, "E": 0.0}, index=index)
    benchmark = pd.DataFrame(0.2, index=index, columns=list(SECTORS))
    portfolio = pd.DataFrame({"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0, "E": 0.0}, index=index)

    effects = brinson_attribution(portfolio, benchmark, returns, SECTORS)

    assert np.allclose(effects["selection"], 0.0)
    assert np.allclose(effects["allocation"].sum(axis=1), 0.02 - 0.008)


def test_brinson_rejects_holdings_in_a_sector_the_benchmark_does_not_hold():
    index = pd.bdate_range("2022-01-03", periods=3)
    returns = pd.DataFrame(0.01, index=index, columns=list(SECTORS))
    benchmark = pd.DataFrame({"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0, "E": 0.0}, index=index)
    portfolio = pd.DataFrame({"A": 0.5, "B": 0.0, "C": 0.5, "D": 0.0, "E": 0.0}, index=index)
    with pytest.raises(ValueError, match="sector the benchmark does not"):
        brinson_attribution(portfolio, benchmark, returns, SECTORS)


def test_sector_deviation_is_half_the_absolute_gap_in_sector_weights():
    index = pd.bdate_range("2022-01-03", periods=1)
    benchmark = pd.DataFrame(0.2, index=index, columns=list(SECTORS))
    portfolio = pd.DataFrame({"A": 0.5, "B": 0.5, "C": 0.0, "D": 0.0, "E": 0.0}, index=index)
    assert active_sector_deviation(portfolio, benchmark, SECTORS).iloc[0] == pytest.approx(0.6)
