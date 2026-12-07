from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class MomentumSpec:
    lookback_months: int = 12
    skip_months: int = 1
    top_n: int = 20

    @property
    def label(self) -> str:
        return f"{self.lookback_months}-{self.skip_months} top {self.top_n}"

    def target_weights(
        self,
        prices: pd.DataFrame,
        signal_dates: pd.DatetimeIndex,
        eligible: pd.DataFrame,
    ) -> pd.DataFrame:
        scores = momentum_scores(prices, signal_dates, self.lookback_months, self.skip_months)
        return top_n_equal_weights(scores, eligible, self.top_n)


def month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar month present in the index."""
    dates = pd.Series(index, index=index)
    return pd.DatetimeIndex(dates.groupby(index.to_period("M")).max().to_numpy())


def momentum_scores(
    prices: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    lookback_months: int = 12,
    skip_months: int = 1,
) -> pd.DataFrame:
    """Trailing return from month t-lookback to month t-skip, observed at each signal date.

    With the defaults this is the standard 12-1 momentum signal: the past year's return
    excluding the most recent month, which tends to show short-term reversal. Only prices
    on or before each signal date are used.
    """
    if not 0 <= skip_months < lookback_months:
        raise ValueError("skip_months must be non-negative and smaller than lookback_months.")
    monthly = prices.reindex(signal_dates)
    return monthly.shift(skip_months) / monthly.shift(lookback_months) - 1


def eligible_universe(
    prices: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    min_history_months: int = 12,
) -> pd.DataFrame:
    """True where a stock trades on the signal date and has at least min_history_months of prices.

    Eligibility is defined separately from the signal so that every strategy variant and the
    equal-weight benchmark draw from the same set of stocks at each date.
    """
    monthly = prices.reindex(signal_dates)
    return monthly.notna() & monthly.shift(min_history_months).notna()


def top_n_equal_weights(scores: pd.DataFrame, eligible: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Equal weights in the top_n eligible stocks by score at each date.

    Dates with fewer than top_n eligible, scored stocks are dropped rather than run with a
    smaller portfolio. Ties are broken by column order so results are deterministic.
    """
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    scores = scores.where(eligible).sort_index(axis=1)
    ranks = scores.rank(axis=1, ascending=False, method="first")
    selected = ranks.le(top_n)
    weights = selected.astype(float).div(top_n)
    return weights[scores.notna().sum(axis=1) >= top_n]


def equal_weights_of(eligible: pd.DataFrame) -> pd.DataFrame:
    counts = eligible.sum(axis=1)
    weights = eligible.astype(float).div(counts.where(counts > 0), axis=0)
    return weights[counts > 0]
