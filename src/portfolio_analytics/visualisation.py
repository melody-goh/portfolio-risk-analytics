from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Colormap, LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

plt.style.use("seaborn-v0_8-whitegrid")


COLORS = {
    "portfolio": "#08090A",
    "benchmark": "#8789C0",
    "accent": "#7CC6FE",
    "positive": "#5DFDCB",
    "negative": "#8789C0",
    "risk": "#7CC6FE",
    "background": "#F4FAFF",
    "grid": "#dfeaf2",
    "neutral": "#4b5563",
    "text": "#08090A",
}


def _format_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(COLORS["background"])
    ax.figure.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c8d3dc")
    ax.spines["bottom"].set_color("#c8d3dc")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.7, alpha=0.7)
    ax.tick_params(colors=COLORS["text"])
    ax.title.set_color(COLORS["text"])
    ax.xaxis.label.set_color(COLORS["text"])
    ax.yaxis.label.set_color(COLORS["text"])


def _label_barh(ax: plt.Axes, values: pd.Series, suffix: str = "%", digits: int = 1) -> None:
    x_min, x_max = ax.get_xlim()
    span = x_max - x_min
    for patch, value in zip(ax.patches, values, strict=False):
        x = patch.get_width()
        y = patch.get_y() + patch.get_height() / 2
        offset = span * 0.012
        ha = "left" if x >= 0 else "right"
        label_x = x + offset if x >= 0 else x - offset
        ax.text(label_x, y, f"{value:.{digits}f}{suffix}", va="center", ha=ha, fontsize=9, color=COLORS["text"])


def _label_grouped_bars(ax: plt.Axes, digits: int = 1) -> None:
    y_min, y_max = ax.get_ylim()
    span = y_max - y_min
    for patch in ax.patches:
        height = patch.get_height()
        offset = span * 0.015
        va = "bottom" if height >= 0 else "top"
        y = height + offset if height >= 0 else height - offset
        ax.text(
            patch.get_x() + patch.get_width() / 2,
            y,
            f"{height:.{digits}f}%",
            ha="center",
            va=va,
            fontsize=8.5,
            color=COLORS["text"],
        )


def _save(fig: plt.Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_cumulative_performance(cumulative: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    data = 1 + cumulative
    data.plot(ax=ax, color=[COLORS["portfolio"], COLORS["benchmark"]], linewidth=2.2)
    ax.set_title("Growth of $1: Buy-and-Hold Portfolio vs SPY")
    ax.set_ylabel("Portfolio value ($)")
    ax.set_xlabel("")
    ax.legend(["Portfolio", "SPY"], frameon=False)
    for column, color in zip(data.columns, [COLORS["portfolio"], COLORS["benchmark"]], strict=False):
        ax.annotate(
            f"${data[column].iloc[-1]:.2f}",
            xy=(data.index[-1], data[column].iloc[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=color,
        )
    _format_axis(ax)
    _save(fig, path)


def plot_drawdowns(drawdowns: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    data = drawdowns * 100
    data.plot(ax=ax, color=[COLORS["portfolio"], COLORS["benchmark"]], linewidth=1.9)
    ax.set_title("Drawdown Profile: Portfolio vs SPY")
    ax.set_ylabel("Drawdown (%)")
    ax.set_xlabel("")
    ax.legend(["Portfolio", "SPY"], frameon=False)
    for column, color in zip(data.columns, [COLORS["portfolio"], COLORS["benchmark"]], strict=False):
        trough_date = data[column].idxmin()
        trough = data[column].min()
        ax.scatter(trough_date, trough, s=28, color=color, zorder=3)
        ax.annotate(
            f"{trough:.1f}%",
            xy=(trough_date, trough),
            xytext=(6, -10),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=color,
        )
    _format_axis(ax)
    _save(fig, path)


def plot_allocation(weights: pd.Series, path: str | Path, ending: pd.Series | None = None) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 5))
    if ending is None:
        data = weights.sort_values() * 100
        data.plot(kind="barh", ax=ax, color=COLORS["accent"])
        ax.set_xlim(0, max(12, data.max() * 1.25))
        _label_barh(ax, data)
    else:
        order = ending.sort_values().index
        data = pd.DataFrame({"Starting weight": weights.reindex(order), "Ending weight": ending.reindex(order)}) * 100
        data.plot(kind="barh", ax=ax, color=[COLORS["accent"], COLORS["portfolio"]], width=0.76)
        ax.set_xlim(0, data.max().max() * 1.22)
        for container in ax.containers:
            labels = [f"{bar.get_width():.1f}%" for bar in container]
            ax.bar_label(container, labels=labels, padding=3, fontsize=8.5, color=COLORS["text"])
        ax.legend(frameon=False)
    ax.set_title("Starting vs Ending Portfolio Weights")
    ax.set_xlabel("Portfolio weight (%)")
    ax.set_ylabel("")
    _format_axis(ax)
    _save(fig, path)


def plot_correlation(corr: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_title("Daily Return Correlation Matrix")
    ax.set_xticks(np.arange(len(corr.columns)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(corr.index)), corr.index)
    for row in range(len(corr.index)):
        for col in range(len(corr.columns)):
            value = corr.iloc[row, col]
            if row == col or abs(value) >= 0.45:
                text_color = "white" if abs(value) > 0.70 else COLORS["text"]
                ax.text(col, row, f"{value:.2f}", ha="center", va="center", fontsize=7.5, color=text_color)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.outline.set_visible(False)
    _format_axis(ax)
    _save(fig, path)


def plot_return_contribution(contrib: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    data = contrib.sort_values("return_contribution")
    values = data["return_contribution"] * 100
    colors = np.where(values >= 0, COLORS["positive"], COLORS["negative"])
    values.plot(kind="barh", ax=ax, color=colors)
    ax.set_title("Contribution to Cumulative Portfolio Return")
    ax.set_xlabel("Contribution to cumulative return (percentage points)")
    ax.set_ylabel("")
    ax.axvline(0, color="#9ca3af", linewidth=1)
    ax.set_xlim(min(0, values.min() * 1.25), values.max() * 1.18)
    _label_barh(ax, values, suffix=" pp")
    _format_axis(ax)
    _save(fig, path)


def plot_risk_contribution(contrib: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    data = contrib.sort_values("risk_contribution_pct")
    values = data["risk_contribution_pct"] * 100
    values.plot(kind="barh", ax=ax, color=COLORS["risk"])
    ax.set_title("Contribution to Portfolio Volatility")
    ax.set_xlabel("Share of portfolio volatility (%)")
    ax.set_ylabel("")
    ax.axvline(10, color="#6b7280", linestyle="--", linewidth=1, alpha=0.8)
    ax.text(10.15, -0.35, "10% capital weight", fontsize=8.5, color=COLORS["neutral"])
    ax.set_xlim(0, values.max() * 1.18)
    _label_barh(ax, values)
    _format_axis(ax)
    _save(fig, path)


def plot_exposure_summary(exposure: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    data = exposure.set_index("cluster")[["starting_weight", "ending_weight", "risk_contribution_pct"]] * 100
    data.columns = ["Starting weight", "Ending weight", "Risk contribution"]
    data.plot(kind="bar", ax=ax, color=[COLORS["accent"], COLORS["portfolio"], COLORS["benchmark"]], width=0.72)
    ax.set_title("Capital Weight vs Risk Contribution by Exposure Cluster")
    ax.set_ylabel("Share of portfolio (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, max(60, data.max().max() * 1.22))
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, frameon=False, ncols=3)
    ax.tick_params(axis="x", rotation=15)
    _label_grouped_bars(ax)
    _format_axis(ax)
    _save(fig, path)


def plot_rolling_active_return(rolling: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    data = rolling * 100
    ax.plot(data.index, data["Portfolio"], color=COLORS["portfolio"], linewidth=1.8, label="Portfolio")
    ax.plot(data.index, data["SPY"], color=COLORS["benchmark"], linewidth=1.8, label="SPY")
    ax.plot(data.index, data["Active"], color=COLORS["accent"], linewidth=1.4, label="Portfolio minus SPY")
    ax.axhline(0, color="#9ca3af", linewidth=1)
    ax.set_title("Rolling 12-Month Return Comparison")
    ax.set_ylabel("Rolling total return (%)")
    ax.set_xlabel("")
    ax.legend(frameon=False)
    _format_axis(ax)
    _save(fig, path)


def plot_stress_scenarios(scenarios: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.8))
    data = scenarios.set_index("scenario")[["portfolio_return", "benchmark_return"]] * 100
    data.columns = ["Portfolio", "SPY"]
    data.plot(kind="bar", ax=ax, color=[COLORS["portfolio"], COLORS["benchmark"]])
    ax.axhline(0, color="#9ca3af", linewidth=1)
    ax.set_title("Historical Stress Scenario Returns")
    ax.set_ylabel("Total return during window (%)")
    ax.set_xlabel("")
    low = min(data.min().min() * 1.18, -1)
    high = max(data.max().max() * 1.35, 2)
    if high < 4:
        high = 4
    ax.set_ylim(low, high)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], frameon=False)
    ax.tick_params(axis="x", rotation=20)
    _label_grouped_bars(ax)
    _format_axis(ax)
    _save(fig, path)


SERIES_COLORS = {
    "Momentum": "#257de0",
    "Equal weight": "#f47230",
    "SPY": "#8a8f98",
    "Stock selection": "#00b894",
    "Sector allocation": "#6a4ce2",
}


def _series_colors(columns: pd.Index) -> list[str]:
    return [SERIES_COLORS.get(column, COLORS["neutral"]) for column in columns]


def _label_line_ends(ax: plt.Axes, data: pd.DataFrame, text: Callable[[float], str]) -> None:
    for column in data.columns:
        last = data[column].dropna()
        ax.annotate(
            text(last.iloc[-1]),
            xy=(last.index[-1], last.iloc[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=COLORS["text"],
        )


def plot_backtest_growth(returns: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    wealth = (1 + returns).cumprod()
    wealth.plot(ax=ax, color=_series_colors(wealth.columns), linewidth=2.0, logy=True)
    ax.set_title("Growth of $1 after costs (log scale)")
    ax.set_ylabel("Value of $1 invested")
    ax.set_xlabel("")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"${y:g}"))
    ax.legend(frameon=False)
    _label_line_ends(ax, wealth, lambda v: f"${v:.1f}")
    _format_axis(ax)
    _save(fig, path)


def plot_backtest_drawdowns(returns: pd.DataFrame, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    wealth = (1 + returns).cumprod()
    drawdowns = (wealth / wealth.cummax() - 1) * 100
    drawdowns.plot(ax=ax, color=_series_colors(drawdowns.columns), linewidth=1.6)
    ax.set_title("Drawdown from previous peak")
    ax.set_ylabel("Drawdown (%)")
    ax.set_xlabel("")
    ax.legend(frameon=False, loc="lower left")
    _format_axis(ax)
    _save(fig, path)


def plot_calendar_active_returns(active: pd.Series, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    values = active * 100
    ax.bar(values.index.astype(str), values, color=SERIES_COLORS["Momentum"], width=0.7)
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.9)
    ax.set_title("Calendar-year return: momentum minus equal weight")
    ax.set_ylabel("Percentage points")
    ax.tick_params(axis="x", rotation=90)
    _format_axis(ax)
    offset = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.015
    for patch, value in zip(ax.patches, values, strict=True):
        y = value + offset if value >= 0 else value - offset
        ax.text(patch.get_x() + patch.get_width() / 2, y, f"{value:+.0f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=8, color=COLORS["text"])
    _save(fig, path)


def plot_cost_sensitivity(costs: pd.DataFrame, breakeven_bps: float, assumed_bps: float, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    active = costs["active_cagr"] * 100
    ax.plot(costs["cost_bps"], active, color=SERIES_COLORS["Momentum"], linewidth=2.0, marker="o", markersize=6)
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.9)
    ax.axvline(assumed_bps, color=COLORS["grid"], linewidth=6, zorder=0)
    ax.annotate(f"base case {assumed_bps:g} bps", xy=(assumed_bps, active.max()), xytext=(6, 0), textcoords="offset points", fontsize=9, color=COLORS["text"])
    if np.isfinite(breakeven_bps) and breakeven_bps > 0:
        ax.scatter([breakeven_bps], [0], s=50, color=COLORS["text"], zorder=3)
        ax.annotate(f"break-even {breakeven_bps:.0f} bps", xy=(breakeven_bps, 0), xytext=(6, 8), textcoords="offset points", fontsize=9, color=COLORS["text"])
    ax.set_title("Momentum CAGR minus equal-weight CAGR by trading cost")
    ax.set_xlabel("Cost per unit of notional traded (bps)")
    ax.set_ylabel("Percentage points per year")
    _format_axis(ax)
    _save(fig, path)


def plot_rolling_beta(betas: pd.DataFrame, path: str | Path, shade: tuple[str, str] | None = None) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    betas.plot(ax=ax, color=_series_colors(betas.columns), linewidth=1.6)
    ax.axhline(1, color=COLORS["neutral"], linewidth=0.9, linestyle="--")
    if shade is not None:
        start, end = pd.Timestamp(shade[0]), pd.Timestamp(shade[1]) + pd.offsets.MonthEnd(0)
        ax.axvspan(start, end, color=COLORS["grid"], zorder=0)
        ax.annotate("worst 3-month\nunderperformance", xy=(end, ax.get_ylim()[1]), xytext=(4, -4), textcoords="offset points", va="top", fontsize=8.5, color=COLORS["text"])
    ax.set_title("Rolling 6-month beta to SPY")
    ax.set_ylabel("Beta")
    ax.set_xlabel("")
    ax.legend(frameon=False, loc="lower left")
    _format_axis(ax)
    _save(fig, path)


def _diverging_cmap() -> Colormap:
    return LinearSegmentedColormap.from_list(
        "active", [SERIES_COLORS["Equal weight"], "#efefef", SERIES_COLORS["Momentum"]]
    )


def plot_robustness_grid(grid: pd.DataFrame, path: str | Path) -> None:
    table = grid.pivot(index="lookback_months", columns="top_n", values="active_cagr_vs_equal_weight") * 100
    t_stats = grid.pivot(index="lookback_months", columns="top_n", values="nw_tstat")
    limit = float(np.abs(table.to_numpy()).max())
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    image = ax.imshow(table, cmap=_diverging_cmap(), vmin=-limit, vmax=limit)
    ax.set_xticks(range(len(table.columns)), [f"Top {n}" for n in table.columns])
    ax.set_yticks(range(len(table.index)), [f"{m}-1 month" for m in table.index])
    for i, lookback in enumerate(table.index):
        for j, top_n in enumerate(table.columns):
            ax.text(j, i, f"{table.loc[lookback, top_n]:+.1f}\n(t = {t_stats.loc[lookback, top_n]:.1f})", ha="center", va="center", fontsize=10, color=COLORS["text"])
    headline = grid[grid["headline"]].iloc[0]
    row, col = list(table.index).index(headline["lookback_months"]), list(table.columns).index(headline["top_n"])
    ax.add_patch(plt.Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, edgecolor=COLORS["text"], linewidth=2))
    ax.set_title("Net CAGR minus equal weight (pp) with Newey-West t\noutlined cell is the headline specification", fontsize=11)
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Percentage points per year")
    _save(fig, path)


def plot_sector_tilts(tilts: pd.Series, path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    values = tilts.sort_values() * 100
    colors = [SERIES_COLORS["Momentum"] if v >= 0 else SERIES_COLORS["Equal weight"] for v in values]
    ax.barh(values.index, values, color=colors, height=0.65)
    ax.axvline(0, color=COLORS["neutral"], linewidth=0.9)
    span = values.max() - values.min()
    ax.set_xlim(values.min() - span * 0.15, values.max() + span * 0.15)
    ax.set_title("Average sector weight: momentum minus equal weight")
    ax.set_xlabel("Percentage points")
    _format_axis(ax)
    _label_barh(ax, values, suffix=" pp")
    _save(fig, path)


def plot_active_return_attribution(daily: pd.DataFrame, path: str | Path) -> None:
    """Cumulative sum of the daily Brinson effects, so the two lines add up to the total active return."""
    effects = daily.T.groupby(level=0).sum().T
    cumulative = effects.rename(columns={"selection": "Stock selection", "allocation": "Sector allocation"}).cumsum() * 100
    cumulative = cumulative[["Stock selection", "Sector allocation"]]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    cumulative.plot(ax=ax, color=_series_colors(cumulative.columns), linewidth=2.0)
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.9)
    ax.set_title("Momentum's active return before costs, split by source (cumulative)")
    ax.set_ylabel("Percentage points")
    ax.set_xlabel("")
    ax.legend(frameon=False, loc="upper left")
    _label_line_ends(ax, cumulative, lambda v: f"{v:+.0f} pp")
    _format_axis(ax)
    _save(fig, path)
