"""Command-line entry point for the momentum study."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))

from portfolio_analytics.artifacts import write_figures, write_metadata, write_tables
from portfolio_analytics.report import build_report
from portfolio_analytics.signals import MomentumSpec
from portfolio_analytics.study import EQUAL_WEIGHT, MOMENTUM, StudyConfig, build_study, load_market_data

HEADLINE_OUTPUT = Path("outputs/backtest")
HEADLINE_REPORT = Path("BACKTEST.md")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    defaults = StudyConfig()
    parser = argparse.ArgumentParser(
        prog="momentum-backtest",
        description="Run the momentum study and write its tables, figures and report. Defaults reproduce the headline results.",
    )
    parser.add_argument("--lookback", type=int, default=defaults.spec.lookback_months, help="signal lookback in months")
    parser.add_argument("--skip", type=int, default=defaults.spec.skip_months, help="most recent months excluded from the signal")
    parser.add_argument("--top-n", type=int, default=defaults.spec.top_n, help="number of stocks held")
    parser.add_argument("--cost-bps", type=float, default=defaults.cost_bps, help="cost per unit of notional traded")
    parser.add_argument("--execution-lag", type=int, default=defaults.execution_lag, help="trading days between signal and trade")
    parser.add_argument("--output-dir", type=Path, default=HEADLINE_OUTPUT, help="where tables and figures are written")
    parser.add_argument("--report", type=Path, help="report path (default: BACKTEST.md for the headline run, otherwise OUTPUT_DIR/REPORT.md)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="cache directory for downloaded data")
    parser.add_argument("--refresh-data", action="store_true", help="download fresh data instead of using the cache")
    args = parser.parse_args(argv)

    config = config_from_args(args)
    is_headline_output = args.output_dir.resolve() == HEADLINE_OUTPUT.resolve()
    if is_headline_output and config != StudyConfig():
        parser.error("a non-default specification would overwrite the headline results; pass --output-dir for variants")
    if args.report is None:
        args.report = HEADLINE_REPORT if is_headline_output else args.output_dir / "REPORT.md"
    return args


def config_from_args(args: argparse.Namespace) -> StudyConfig:
    return StudyConfig(
        spec=MomentumSpec(lookback_months=args.lookback, skip_months=args.skip, top_n=args.top_n),
        cost_bps=args.cost_bps,
        execution_lag=args.execution_lag,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = config_from_args(args)

    data = load_market_data(config, args.data_dir, refresh=args.refresh_data)
    study = build_study(data, config)

    write_tables(study, args.output_dir)
    write_figures(study, args.output_dir / "figures")
    write_metadata(study, data, args.output_dir)
    figures = Path(os.path.relpath(args.output_dir / "figures", args.report.parent)).as_posix()
    args.report.write_text(build_report(study, figures))

    comparison = study.relative.loc["Momentum vs equal weight"]
    print(f"{config.spec.label}, {config.cost_bps:g} bps: {MOMENTUM} {study.performance.loc[MOMENTUM, 'cagr']:.2%} a year, "
          f"{EQUAL_WEIGHT} {study.performance.loc[EQUAL_WEIGHT, 'cagr']:.2%}, t = {comparison['nw_tstat']:.2f}")
    print(f"Report written to {args.report}")
    if not study.unreviewed_moves.empty:
        tickers = ", ".join(study.unreviewed_moves["ticker"])
        print(f"Warning: flagged price moves not yet reviewed in universe.py: {tickers}", file=sys.stderr)
    return 0
