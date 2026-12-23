"""Deterministic next-open backtesting: target weights in, a cash ledger out."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise

import numpy as np
import pandas as pd

from tragent.quant.metrics import TRADING_DAYS_PER_YEAR, analyze_drawdown, return_statistics
from tragent.quant.models import (
    AlignedMarketData,
    BacktestCosts,
    BarInterval,
    Direction,
    PerformanceMetrics,
    SegmentBacktestResult,
    SegmentName,
    StrategyConfig,
    TradeEvent,
)
from tragent.quant.sessions import bar_sessions, is_minute
from tragent.quant.strategies import target_weights

# A study tests in rounds: each round locks one strategy on the bars before its window, which then
# joins the next round's training. A daily study has three; a minute study, whose few sessions
# leave a test window nothing to spare, tests once.
DAILY_ROUNDS = 3
# Every ledger starts from this cash, so its trades show realistic share counts; its equity is
# reported per unit of it.
_INITIAL_CASH = 10_000.0


def study_rounds(bar_interval: BarInterval) -> int:
    return DAILY_ROUNDS if bar_interval == "1d" else 1


def round_bounds(data: AlignedMarketData) -> tuple[int, ...]:
    """The first bar of each round's test window, then the end of the bars.

    A daily study first trains on two fifths of its bars and each round tests the next fifth; a
    minute study trains on its training sessions and tests on its test sessions.
    """
    rows = len(data.asset.bars)
    if data.training_sessions is not None:
        sessions = bar_sessions(data.asset.bars)
        first_test_session = sessions.unique()[data.training_sessions]
        starts = (int(sessions.searchsorted(first_test_session)),)
    else:
        starts = tuple(rows * (2 + k) // 5 for k in range(DAILY_ROUNDS))
    bounds = (*starts, rows)
    if starts[0] < 2 or any(stop - start < 2 for start, stop in pairwise(bounds)):
        raise ValueError("a study needs at least two bars before and in each round")
    return bounds


def run_training(
    data: AlignedMarketData,
    config: StrategyConfig,
    *,
    round: int,
    costs: BacktestCosts,
    direction: Direction,
) -> SegmentBacktestResult:
    """One strategy on the bars before the round's test window."""
    split_index = round_bounds(data)[round - 1]
    executed = _executed(data, config, direction, 0, split_index)
    return _run_segment(data, executed, "training", start=0, costs=costs)


def run_window_test(
    data: AlignedMarketData,
    config: StrategyConfig,
    *,
    round: int,
    costs: BacktestCosts,
    direction: Direction,
) -> SegmentBacktestResult:
    """One frozen strategy on the round's test window."""
    start, stop = round_bounds(data)[round - 1 : round + 1]
    executed = _executed(data, config, direction, start, stop)
    return _run_segment(data, executed, "test", start=start, costs=costs)


def run_walk_forward(
    data: AlignedMarketData,
    configs: Sequence[StrategyConfig],
    *,
    costs: BacktestCosts,
    direction: Direction,
) -> SegmentBacktestResult:
    """Each round's locked strategy trading its round's window, in one account across them all."""
    bounds = round_bounds(data)
    executed = pd.concat(
        _executed(data, config, direction, start, stop)
        for config, (start, stop) in zip(configs, pairwise(bounds), strict=True)
    )
    return _run_segment(data, executed, "walk_forward", start=bounds[0], costs=costs)


def training_bars(data: AlignedMarketData, round: int) -> pd.DataFrame:
    """The asset's bars before the round's test window, the only bars it may study."""
    return data.asset.bars.iloc[: round_bounds(data)[round - 1]]


def _executed(
    data: AlignedMarketData, config: StrategyConfig, direction: Direction, start: int, stop: int
) -> pd.Series:
    """The weight each bar of ``start:stop`` fills at its open: the target the bar before set,
    from the bars before ``stop`` only. A window opens with the position its bars inherit, and the
    first bar of the data starts from cash."""
    targets = target_weights(data.asset.bars.iloc[:stop], config, direction)
    return targets.shift(1, fill_value=0.0).iloc[start:]


def _run_segment(
    data: AlignedMarketData,
    executed: pd.Series,
    segment: SegmentName,
    *,
    start: int,
    costs: BacktestCosts,
) -> SegmentBacktestResult:
    """Fill the executed weights from bar ``start`` at each open, beside buy-and-hold references."""
    stop = start + len(executed)
    asset = data.asset.bars.iloc[start:stop]
    minute = is_minute(asset)
    hold = rebalance_targets(pd.Series(1.0, index=asset.index))
    if data.benchmark is None:
        benchmark = None
    else:
        benchmark = simulate(
            data.benchmark.bars.iloc[start:stop], hold, data.benchmark.symbol, costs=costs
        )
    strategy = simulate(
        asset,
        rebalance_targets(executed),
        data.asset.symbol,
        costs=costs,
        fills_at_close=minute,
    )
    buy_and_hold = simulate(asset, hold, data.asset.symbol, costs=costs)
    metrics = PerformanceMetrics(
        **asdict(return_statistics(strategy.equity, annualize=not minute)),
        trade_count=len(strategy.trades),
        turnover=float(strategy.turnover.sum()),
        asset_buy_and_hold_return=float(buy_and_hold.equity.iloc[-1] - 1.0),
        benchmark_return=None if benchmark is None else float(benchmark.equity.iloc[-1] - 1.0),
    )
    return SegmentBacktestResult(
        segment=segment,
        equity_curve=strategy.equity,
        positions=executed.rename("position"),
        asset_buy_and_hold_equity_curve=buy_and_hold.equity,
        benchmark_equity_curve=None if benchmark is None else benchmark.equity,
        metrics=metrics,
        drawdown=analyze_drawdown(strategy.equity),
        mean_exposure=float(strategy.exposure.mean()),
        trades=strategy.trades,
    )


def rebalance_targets(weights: pd.Series) -> pd.Series:
    """A weight path as rebalance rows: only the bars where the weight changes."""
    return weights.where(weights.ne(weights.shift()))


@dataclass(frozen=True, slots=True)
class Ledger:
    equity: pd.Series
    exposure: pd.Series
    turnover: pd.Series
    trades: tuple[TradeEvent, ...]


def simulate(
    bars: pd.DataFrame,
    targets: pd.Series,
    symbol: str,
    *,
    costs: BacktestCosts,
    fills_at_close: bool = False,
) -> Ledger:
    """Trade one symbol to target weights of current equity at each open, and mark at each close.

    A target is the weight from that bar's open, negative for a short; a missing one holds the
    shares, so the weight drifts with the price until the next rebalance. A sale settles before a
    cover or buy, a buy never spends more than the cash, and trading costs are charged on traded
    value, in cash. A short held past a session's close pays a 252nd of the annual borrow fee on
    its value.

    With ``fills_at_close``, a session's first target, which the session before decided on its
    last bar, fills at that bar's close instead, as a minute deployment trades it after hours.
    """
    opens = bars["open"].to_numpy(dtype=float)
    closes = bars["close"].to_numpy(dtype=float)
    weights = targets.to_numpy(dtype=float)
    rate = costs.cost_rate
    borrow_rate = costs.borrow_bps / 10_000 / TRADING_DAYS_PER_YEAR
    index = bars.index
    sessions = bar_sessions(bars)
    held_overnight = np.append(sessions[1:] != sessions[:-1], True)
    cash = _INITIAL_CASH
    shares = 0.0
    # Signed cost basis: what a long cost, or minus what a short raised, net of trading costs.
    basis = 0.0
    events: list[TradeEvent] = []
    equity_values, exposure_values = [], []

    def record(date, price, action, quantity, trading_cost, net_cash, realized):
        nonlocal cash, shares, basis
        cash += net_cash
        if abs(shares) <= 1e-12:
            shares = basis = 0.0
        events.append(
            TradeEvent(
                date=pd.Timestamp(date),
                symbol=symbol,
                action=action,
                price=price,
                quantity=quantity,
                trading_cost=trading_cost,
                net_cash=net_cash,
                realized_profit=realized,
                average_cost_after=basis / shares if shares else None,
                position_quantity_after=shares,
                cash_balance_after=cash,
            )
        )

    def rebalance(date, price, weight):
        nonlocal shares, basis
        desired = weight * (cash + shares * price) / price
        if desired < shares:
            # Sell what is long, then short the rest.
            sold = min(shares - desired, max(shares, 0.0))
            if sold > 0:
                gross_value = sold * price
                trading_cost = gross_value * rate
                average_cost = basis / shares
                shares -= sold
                basis -= sold * average_cost
                net_cash = gross_value - trading_cost
                realized = net_cash - sold * average_cost
                record(date, price, "sell", sold, trading_cost, net_cash, realized)
            shorted = shares - desired
            if shorted > 0:
                gross_value = shorted * price
                trading_cost = gross_value * rate
                shares -= shorted
                basis -= gross_value - trading_cost
                net_cash = gross_value - trading_cost
                record(date, price, "short", shorted, trading_cost, net_cash, None)
        if desired > shares and shares < 0:
            covered = min(desired - shares, -shares)
            gross_value = covered * price
            trading_cost = gross_value * rate
            average_cost = basis / shares
            shares += covered
            basis += covered * average_cost
            outflow = gross_value + trading_cost
            realized = covered * average_cost - outflow
            record(date, price, "cover", covered, trading_cost, -outflow, realized)
        if desired > shares:
            outflow = min((desired - shares) * price, cash)
            trading_cost = outflow * rate
            quantity = (outflow - trading_cost) / price
            shares += quantity
            basis += outflow
            record(date, price, "buy", quantity, trading_cost, max(-outflow, -cash), None)

    filled_at_close = False
    for row, date in enumerate(index):
        if not filled_at_close and not np.isnan(weights[row]):
            rebalance(date, opens[row], weights[row])
        filled_at_close = False
        close = closes[row]
        if held_overnight[row]:
            if fills_at_close and row + 1 < len(index) and not np.isnan(weights[row + 1]):
                rebalance(date, close, weights[row + 1])
                filled_at_close = True
            cash -= borrow_rate * max(-shares, 0.0) * close
        equity = cash + shares * close
        equity_values.append(equity)
        exposure_values.append(abs(shares) * close / equity)

    equity = pd.Series(equity_values, index=index, name="equity") / _INITIAL_CASH
    held_target = pd.Series(weights, index=index).ffill().fillna(0.0)
    turnover = held_target.diff().fillna(held_target.iloc[0]).abs()
    return Ledger(
        equity=equity,
        exposure=pd.Series(exposure_values, index=index, name="exposure"),
        turnover=turnover.rename("turnover"),
        trades=tuple(events),
    )
