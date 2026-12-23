"""Technical indicators the rule language reads from bars, and the RSI the intraday policies share."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tragent.quant.sessions import bar_sessions


def calculate_rsi(close: pd.Series, window: int) -> pd.Series:
    """Wilder RSI, seeded with the first window's average gain and loss."""
    prices = close.to_numpy(dtype=float)
    changes = np.diff(prices)

    def smooth(values: np.ndarray) -> np.ndarray:
        values[window - 1] = values[:window].mean()
        seeded = pd.Series(values[window - 1 :])
        return seeded.ewm(alpha=1 / window, adjust=False).mean().to_numpy()

    gains = smooth(np.maximum(changes, 0.0))
    losses = smooth(np.maximum(-changes, 0.0))
    total = gains + losses
    result = np.full(len(close), np.nan)
    result[window:] = np.divide(100 * gains, total, out=np.full_like(total, 50.0), where=total != 0)
    # A live session is padded with empty bars. EWM would carry the last RSI into them.
    result[np.maximum.accumulate(np.isnan(prices))] = np.nan
    return pd.Series(result, index=close.index, name="rsi")


def average_true_range(bars: pd.DataFrame, window: int) -> pd.Series:
    """Wilder's average true range."""
    return _wilder(_true_range(bars), window)


def stochastic(bars: pd.DataFrame, window: int) -> pd.Series:
    """Where the close sits in the window's range, 0 to 100; a flat window is 50."""
    low = bars["low"].rolling(window, min_periods=window).min()
    high = bars["high"].rolling(window, min_periods=window).max()
    span = high - low
    return (100 * (bars["close"] - low) / span.where(span > 0)).where(span != 0, 50.0)


def kdj(bars: pd.DataFrame, window: int, line: str) -> pd.Series:
    """KDJ with the usual 3 and 3 smoothing: K and D start at 50 and move a third of the way."""
    k = _smooth_from_50(stochastic(bars, window))
    d = _smooth_from_50(k)
    return {"k": k, "d": d, "j": 3 * k - 2 * d}[line]


def typical_price(bars: pd.DataFrame) -> pd.Series:
    return (bars["high"] + bars["low"] + bars["close"]) / 3


def vwap(bars: pd.DataFrame) -> pd.Series:
    """The volume-weighted typical price so far in each session of minute bars."""
    sessions = bar_sessions(bars)
    traded = (typical_price(bars) * bars["volume"]).groupby(sessions).cumsum()
    return traded / bars["volume"].groupby(sessions).cumsum().replace(0, np.nan)


def commodity_channel_index(bars: pd.DataFrame, window: int) -> pd.Series:
    """The typical price's distance from its mean in units of 0.015 mean absolute deviations."""
    typical = typical_price(bars)
    mean = typical.rolling(window, min_periods=window).mean()
    deviation = typical.rolling(window, min_periods=window).apply(
        lambda values: np.abs(values - values.mean()).mean(), raw=True
    )
    return (typical - mean) / (0.015 * deviation.where(deviation > 0))


def directional_movement(bars: pd.DataFrame, window: int, line: str) -> pd.Series:
    """Wilder's +DI, -DI, or ADX, from 0 to 100."""
    up = bars["high"].diff()
    down = -bars["low"].diff()
    plus = up.where((up > down) & (up > 0), 0.0).where(up.notna())
    minus = down.where((down > up) & (down > 0), 0.0).where(down.notna())
    true_range = _wilder(_true_range(bars), window)
    plus_di = 100 * _wilder(plus, window) / true_range.where(true_range > 0)
    minus_di = 100 * _wilder(minus, window) / true_range.where(true_range > 0)
    if line == "plus":
        return plus_di
    if line == "minus":
        return minus_di
    total = plus_di + minus_di
    dx = (100 * (plus_di - minus_di).abs() / total.where(total > 0)).where(total != 0, 0.0)
    return _wilder(dx, window)


def money_flow_index(bars: pd.DataFrame, window: int) -> pd.Series:
    """The share of the window's money flow on rising typical prices, 0 to 100."""
    typical = typical_price(bars)
    flow = typical * bars["volume"]
    change = typical.diff()
    rising = flow.where(change > 0, 0.0).where(change.notna())
    falling = flow.where(change < 0, 0.0).where(change.notna())
    rising_sum = rising.rolling(window, min_periods=window).sum()
    total = rising_sum + falling.rolling(window, min_periods=window).sum()
    return (100 * rising_sum / total.where(total > 0)).where(total != 0, 50.0)


def on_balance_volume(bars: pd.DataFrame) -> pd.Series:
    """Volume added on up closes and taken away on down closes, from 0 at the first bar."""
    direction = np.sign(bars["close"].diff()).fillna(0.0)
    return (direction * bars["volume"]).cumsum()


def parabolic_sar(bars: pd.DataFrame, step: float, maximum: float) -> pd.Series:
    """Wilder's parabolic stop and reverse, below the bars in an uptrend and above in a downtrend."""
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    sar = np.full(len(close), np.nan)
    if len(close) < 2:
        return pd.Series(sar, index=bars.index)
    rising = close[1] >= close[0]
    sar[1] = low[0] if rising else high[0]
    extreme = high[1] if rising else low[1]
    factor = step
    for bar in range(2, len(close)):
        level = sar[bar - 1] + factor * (extreme - sar[bar - 1])
        if rising:
            level = min(level, low[bar - 1], low[bar - 2])
            if low[bar] < level:
                rising, level, extreme, factor = False, extreme, low[bar], step
            elif high[bar] > extreme:
                extreme, factor = high[bar], min(factor + step, maximum)
        else:
            level = max(level, high[bar - 1], high[bar - 2])
            if high[bar] > level:
                rising, level, extreme, factor = True, extreme, high[bar], step
            elif low[bar] < extreme:
                extreme, factor = low[bar], min(factor + step, maximum)
        sar[bar] = level
    return pd.Series(sar, index=bars.index)


def supertrend(bars: pd.DataFrame, window: int, multiplier: float) -> pd.Series:
    """The SuperTrend line, multiplier ATRs from the bar's midpoint, below the close in an uptrend.

    The trend flips when the close crosses the band on the other side, and each band only tightens
    while the trend lasts.
    """
    middle = ((bars["high"] + bars["low"]) / 2).to_numpy(dtype=float)
    offset = multiplier * average_true_range(bars, window).to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    line = np.full(len(close), np.nan)
    rising: bool | None = None
    upper = lower = np.nan
    for bar in np.flatnonzero(np.isfinite(offset)):
        band_upper, band_lower = middle[bar] + offset[bar], middle[bar] - offset[bar]
        if rising is None:
            upper, lower, rising = band_upper, band_lower, bool(close[bar] >= middle[bar])
        else:
            before = close[bar - 1]
            upper = band_upper if band_upper < upper or before > upper else upper
            lower = band_lower if band_lower > lower or before < lower else lower
            if rising and close[bar] < lower:
                rising = False
            elif not rising and close[bar] > upper:
                rising = True
        line[bar] = lower if rising else upper
    return pd.Series(line, index=bars.index)


def td_countdown(bars: pd.DataFrame, side: str) -> pd.Series:
    """DeMark's countdown toward 13 after a nine-bar setup, 0 while none is running.

    A buy setup is nine closes in a row below the close four bars earlier; its countdown counts
    closes at or below the low two bars earlier, not necessarily in a row, and reaches 13 only on a
    bar whose low is at or below the eighth count's close. A new buy setup restarts the count, and
    a sell setup cancels it. A sell countdown mirrors it with highs. The count shows 13 on the bar
    it completes, then 0.
    """
    buy = side == "buy"
    close = bars["close"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    high = bars["high"].to_numpy(dtype=float)
    counts = np.full(len(close), np.nan)
    below_run = above_run = count = 0
    running = False
    eighth = np.nan
    for bar in range(4, len(close)):
        below_run = below_run + 1 if close[bar] < close[bar - 4] else 0
        above_run = above_run + 1 if close[bar] > close[bar - 4] else 0
        own, other = (below_run, above_run) if buy else (above_run, below_run)
        if other == 9:
            running, count = False, 0
        if own == 9:
            running, count = True, 0
        if running and (close[bar] <= low[bar - 2] if buy else close[bar] >= high[bar - 2]):
            if count < 12:
                count += 1
                if count == 8:
                    eighth = close[bar]
            elif low[bar] <= eighth if buy else high[bar] >= eighth:
                count = 13
        counts[bar] = count if running else 0
        if count == 13:
            running, count = False, 0
    return pd.Series(counts, index=bars.index)


def _true_range(bars: pd.DataFrame) -> pd.Series:
    before = bars["close"].shift(1)
    return pd.concat(
        [bars["high"] - bars["low"], (bars["high"] - before).abs(), (bars["low"] - before).abs()],
        axis=1,
    ).max(axis=1, skipna=False)


def _wilder(values: pd.Series, window: int) -> pd.Series:
    return values.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def _smooth_from_50(values: pd.Series) -> pd.Series:
    """Move from 50 a third of the way toward each known value."""
    seeded = pd.Series(np.r_[50.0, values.to_numpy(dtype=float)])
    smoothed = seeded.ewm(alpha=1 / 3, adjust=False, ignore_na=True).mean()
    return pd.Series(smoothed.to_numpy()[1:], index=values.index).where(values.notna())
