from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    gross_returns: pd.Series
    traded_notional: pd.Series
    weights: pd.DataFrame
    trades: pd.DataFrame
    cost_bps: float

    @property
    def returns(self) -> pd.Series:
        return self.net_returns(self.cost_bps)

    def net_returns(self, cost_bps: float) -> pd.Series:
        """Daily returns after charging cost_bps on every unit of notional traded.

        Costs do not change what is held, so any cost level can be applied to the same
        gross path without re-running the simulation.
        """
        cost = self.traded_notional * cost_bps / 10_000
        return ((1 + self.gross_returns) * (1 - cost) - 1).rename(self.gross_returns.name)

    def annual_turnover(self) -> float:
        """Average one-way turnover per year, excluding the initial purchase."""
        rebalances = self.trades.iloc[1:]
        years = len(self.gross_returns) / 252
        return float(rebalances["turnover"].sum() / years)


def run_backtest(
    asset_returns: pd.DataFrame,
    target_weights: pd.DataFrame,
    cost_bps: float = 10.0,
    execution_lag: int = 1,
    name: str = "strategy",
) -> BacktestResult:
    """Simulate a long-only portfolio that trades to target weights after each signal date.

    Targets are indexed by signal date and computed from data up to that close. Trades
    execute at the close execution_lag trading days later, so with the default lag of one
    the new portfolio earns nothing until the second trading day after the signal.
    Between trades, weights drift with realised returns.
    """
    if execution_lag < 0:
        raise ValueError("execution_lag cannot be negative.")
    if target_weights.empty:
        raise ValueError("No target weights supplied.")
    if not np.allclose(target_weights.sum(axis=1), 1.0):
        raise ValueError("Each row of target weights must sum to 1.")

    tickers = list(target_weights.columns)
    missing = sorted(set(tickers) - set(asset_returns.columns))
    if missing:
        raise ValueError(f"Returns missing for targeted tickers: {missing}")

    dates = asset_returns.index
    schedule = _execution_schedule(dates, target_weights.index, execution_lag)
    targets = target_weights.loc[list(schedule.values())].fillna(0.0).to_numpy()
    trade_rows = {position: row for row, position in enumerate(schedule)}

    returns = asset_returns[tickers].to_numpy()
    start = min(schedule)
    n_days = len(dates) - start
    gross = np.zeros(n_days)
    traded = np.zeros(n_days)
    weight_path = np.zeros((n_days, len(tickers)))
    trade_log = []

    weights = np.zeros(len(tickers))
    for step, position in enumerate(range(start, len(dates))):
        if step > 0:
            day_returns = returns[position]
            held = weights != 0
            if np.isnan(day_returns[held]).any():
                gaps = [tickers[i] for i in np.flatnonzero(held & np.isnan(day_returns))]
                raise ValueError(f"Missing return on {dates[position].date()} for held positions {gaps}")
            day_returns = np.where(held, day_returns, 0.0)
            gross[step] = weights @ day_returns
            weights = weights * (1 + day_returns) / (1 + gross[step])

        if position in trade_rows:
            target = targets[trade_rows[position]]
            traded[step] = np.abs(target - weights).sum()
            trade_log.append(
                {
                    "signal_date": schedule[position],
                    "trade_date": dates[position],
                    "traded_notional": traded[step],
                    "turnover": traded[step] / 2,
                    "names_added": int(((target > 0) & (weights == 0)).sum()),
                    "names_removed": int(((target == 0) & (weights > 0)).sum()),
                }
            )
            weights = target.copy()

        weight_path[step] = weights

    index = dates[start:]
    return BacktestResult(
        gross_returns=pd.Series(gross, index=index, name=name),
        traded_notional=pd.Series(traded, index=index, name=name),
        weights=pd.DataFrame(weight_path, index=index, columns=tickers),
        trades=pd.DataFrame(trade_log),
        cost_bps=cost_bps,
    )


def _execution_schedule(
    dates: pd.DatetimeIndex,
    signal_dates: pd.DatetimeIndex,
    execution_lag: int,
) -> dict[int, pd.Timestamp]:
    """Map each executable trade-date position to the signal date that produced it."""
    positions = dates.get_indexer(signal_dates)
    if (positions < 0).any():
        unknown = signal_dates[positions < 0]
        raise ValueError(f"Signal dates not found in return index: {list(unknown[:3])}")

    schedule = {}
    for signal_date, position in zip(signal_dates, positions + execution_lag, strict=True):
        if position < len(dates):
            schedule[int(position)] = signal_date
    if not schedule:
        raise ValueError("No signal date leaves room for execution within the return history.")
    return schedule
