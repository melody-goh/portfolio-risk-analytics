"""End-to-end checks of the momentum study on synthetic data, with no network access."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from portfolio_analytics.artifacts import write_figures, write_metadata, write_tables
from portfolio_analytics.cli import parse_args
from portfolio_analytics.report import build_report
from portfolio_analytics.signals import MomentumSpec
from portfolio_analytics.study import EQUAL_WEIGHT, MOMENTUM, SPY, MarketData, StudyConfig, build_study

SECTORS = ("Technology", "Energy", "Health Care")


def synthetic_market(seed: int = 0) -> tuple[MarketData, dict[str, str]]:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2014-12-01", "2021-12-31")
    n_stocks = 30
    market = rng.normal(0.0004, 0.01, len(index))
    stock_returns = market[:, None] * rng.uniform(0.6, 1.4, n_stocks) + rng.normal(0, 0.015, (len(index), n_stocks))
    tickers = [f"S{i:02d}" for i in range(n_stocks)]
    prices = pd.DataFrame(100 * np.cumprod(1 + stock_returns, axis=0), index=index, columns=tickers)
    prices.loc[:"2016-06-30", "S29"] = np.nan
    prices["SPY"] = 100 * np.cumprod(1 + market + rng.normal(0, 0.002, len(index)))

    months = pd.date_range("2014-12-31", "2021-12-31", freq="ME")
    factors = pd.DataFrame(rng.normal(0, 0.03, (len(months), 4)), index=months, columns=["MKT", "SMB", "HML", "UMD"])
    factors["RF"] = 0.001
    sectors = {ticker: SECTORS[i % len(SECTORS)] for i, ticker in enumerate(tickers)}
    return MarketData(raw_prices=prices, rate_quotes=pd.Series(2.0, index=index), factors=factors), sectors


def small_config(sectors: dict[str, str], **overrides) -> StudyConfig:
    settings = {
        "spec": MomentumSpec(lookback_months=12, skip_months=1, top_n=5),
        "universe": sectors,
        "price_start": "2014-12-01",
        "price_end": "2021-12-31",
        "periods": {"First half": ("2016-01-01", "2018-12-31"), "Second half": ("2019-01-01", "2021-12-31")},
        "robustness_lookbacks": (6, 12),
        "robustness_top_n": (5, 10),
        "cost_grid_bps": (0, 10, 50),
        "lag_choices": (0, 3),
        "block_choices": (1, 6),
        "n_bootstrap": 200,
        "known_data_issues": {},
        "reviewed_moves": {},
        "spinoff_checks": (),
    }
    return StudyConfig(**{**settings, **overrides})


@pytest.fixture(scope="module")
def study_inputs():
    data, sectors = synthetic_market()
    config = small_config(sectors)
    return data, config, build_study(data, config)


def test_study_produces_complete_aligned_results(study_inputs):
    _, _, study = study_inputs
    assert list(study.returns.columns) == [MOMENTUM, EQUAL_WEIGHT, SPY]
    assert study.returns.notna().all().all()
    assert study.performance.index.is_unique
    assert {MOMENTUM, EQUAL_WEIGHT, SPY, f"{MOMENTUM} before costs"} <= set(study.performance.index)
    assert study.robustness["headline"].sum() == 1
    assert len(study.robustness) == 4
    assert study.costs["momentum_cagr"].is_monotonic_decreasing


def test_late_listing_is_never_held_before_it_is_eligible(study_inputs):
    _, _, study = study_inputs
    held = study.momentum.weights["S29"]
    assert (held.loc[:"2017-06-30"] == 0).all()


def test_study_is_deterministic(study_inputs):
    data, config, study = study_inputs
    again = build_study(data, config)
    pd.testing.assert_frame_equal(study.performance, again.performance)
    pd.testing.assert_frame_equal(study.relative, again.relative)
    pd.testing.assert_frame_equal(study.inference, again.inference)


def test_report_renders_every_section_without_missing_values(study_inputs):
    _, _, study = study_inputs
    report = build_report(study, "figures")
    for heading in ["## Result", "## Strategy", "## Is The Edge Real?", "## Does It Behave Like Momentum?", "## Trading Costs", "## Stock Selection Or Sector Rotation?", "## Robustness", "## Bias Controls"]:
        assert heading in report
    assert not re.search(r"\bnan\b|\binf\b", report, flags=re.IGNORECASE)
    assert "{" not in report.replace("{:", "")


def test_unreviewed_large_moves_are_called_out(study_inputs):
    data, config, _ = study_inputs
    strict = build_study(data, small_config(config.universe, move_threshold=0.03))
    assert not strict.unreviewed_moves.empty
    assert "Not yet reviewed" in build_report(strict, "figures")


def test_artifacts_are_written(study_inputs, tmp_path):
    data, _, study = study_inputs
    write_tables(study, tmp_path)
    write_figures(study, tmp_path / "figures")
    write_metadata(study, data, tmp_path)
    assert (tmp_path / "performance.csv").exists()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 8
    metadata = json.loads((tmp_path / "run_metadata.json").read_text())
    assert metadata["spec"]["top_n"] == 5
    assert len(metadata["input_hashes"]["prices"]) == 16


def test_cli_refuses_to_overwrite_headline_results_with_a_variant():
    with pytest.raises(SystemExit):
        parse_args(["--top-n", "10"])


def test_cli_sends_variants_to_their_own_report(tmp_path):
    args = parse_args(["--top-n", "10", "--output-dir", str(tmp_path / "top10")])
    assert args.report == tmp_path / "top10" / "REPORT.md"
