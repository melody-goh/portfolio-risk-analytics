from __future__ import annotations

import math


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def pp(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f} percentage points"


def pp_short(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f} pp"


def signed_pp(value: float, digits: int = 1) -> str:
    return f"{value * 100:+.{digits}f} pp"


def num(value: float, digits: int = 2) -> str:
    return "n/a" if value is None or math.isnan(value) else f"{value:.{digits}f}"
