"""Training and evaluating strategies on the study's frozen market data."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import UTC, datetime
from hashlib import sha256
from itertools import pairwise

import pandas as pd

from tragent.quant import rules
from tragent.quant.backtest import (
    round_bounds,
    run_training,
    run_walk_forward,
    run_window_test,
    training_bars,
)
from tragent.quant.events import event_windows, with_events
from tragent.quant.macro import market_closes, with_market_closes
from tragent.quant.market_data import MarketDataDownloadError, daily_study, minute_study
from tragent.quant.metrics import holding_statistics, largest_declines
from tragent.quant.models import (
    INTRADAY_RSI_BASELINE,
    INTRADAY_RSI_VARIANTS,
    AlignedMarketData,
    IntradayRsiConfig,
    MarketData,
    RuleConfig,
    StrategyConfig,
    StrategyName,
    strategy_name,
    strategy_parameters,
)
from tragent.quant.sessions import bar_sessions, is_minute
from tragent.research.agent.finalization import finish_stopped
from tragent.research.agent.models import ToolObservation
from tragent.research.agent.workspace import (
    CandidateRecord,
    LockRound,
    ResearchWorkspace,
    RoundLock,
    SegmentRecord,
    TestWindow,
    ToolCallRecord,
    canonical_json,
)

_LARGEST_DECLINES = 3


def backtest_fingerprint(config: StrategyConfig) -> str:
    """Hash a strategy's canonical identity; the goal, its data and costs are the study's own."""

    parameters = strategy_parameters(config)
    parameters.pop("name", None)  # A display label does not change the trades.
    payload = {"strategy_name": strategy_name(config), "parameters": parameters}
    return sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def get_market_data(workspace: ResearchWorkspace) -> ToolObservation:
    """Load the goal's bars, with the events it avoids marked, and freeze them for the study."""

    goal = workspace.goal
    try:
        data = _download(workspace)
        bounds = round_bounds(data)
    except MarketDataDownloadError:
        # Nothing else is offered before the data is loaded, so any earlier call failed the same.
        if not workspace.journal:
            return ToolObservation.error("The market data download failed; try once more.")
        finish_stopped(workspace, "failed", "market_data_download_failed")
        return ToolObservation.error("The market data download failed again; the study stops.")
    except ValueError:
        finish_stopped(workspace, "failed", "market_data_invalid")
        return ToolObservation.error("The market data is incomplete or too short; the study stops.")
    bars = data.asset.bars
    workspace.test_windows = [
        TestWindow(start=bars.index[start], end=bars.index[stop - 1])
        for start, stop in pairwise(bounds)
    ]
    sessions = bar_sessions(bars)
    if goal.avoid_earnings or goal.avoid_fed_decisions:
        windows = event_windows(
            goal.symbol,
            sessions[0].date(),
            earnings=goal.avoid_earnings,
            fed_decisions=goal.avoid_fed_decisions,
        )
        data = _with_bars(data, with_events(bars, windows))
    workspace.store_market_data(data)
    kind = "regular-session minute" if is_minute(bars) else "daily"
    identifiers = {"asset": goal.symbol, "interval": goal.bar_interval}
    if data.benchmark is not None:
        identifiers["benchmark"] = data.benchmark.symbol
    return ToolObservation.success(
        f"Loaded {len(bars)} {kind} bars over {sessions.nunique()} sessions, from "
        f"{sessions[0].date()} to {sessions[-1].date()}.",
        identifiers=identifiers,
        warnings=data.warnings,
    )


def _download(workspace: ResearchWorkspace) -> AlignedMarketData:
    goal, context = workspace.goal, workspace.context
    if goal.bar_interval == "1m":
        sessions = goal.training_sessions + goal.test_sessions
        bars = context.minute_bars.get_minute_bars(goal.symbol, goal.end_date, sessions)
        return minute_study(goal.symbol, bars, goal.training_sessions)

    def market(symbol: str) -> MarketData:
        return MarketData(
            symbol, context.provider.get_daily_bars(symbol, goal.start_date, goal.end_date)
        )

    benchmark = goal.benchmark_symbol
    return daily_study(market(goal.symbol), None if benchmark is None else market(benchmark))


def calculate_asset_statistics(workspace: ResearchWorkspace) -> ToolObservation:
    """Describe holding the asset over the current training bars only."""

    bars = training_bars(workspace.aligned_data, workspace.round)
    minute = is_minute(bars)
    statistics = holding_statistics(bars["close"], annualize=not minute)

    def when(timestamp: pd.Timestamp) -> str:
        return str(timestamp if minute else timestamp.date())

    declines = "; ".join(
        f"{decline.depth:.1%} from {when(decline.peak)} to {when(decline.trough)}, "
        + ("not recovered" if decline.recovery is None else f"recovered {when(decline.recovery)}")
        for decline in largest_declines(bars["close"], _LARGEST_DECLINES)
    )
    return ToolObservation.success(
        f"Statistics of holding {workspace.goal.symbol} over the training bars. "
        f"Largest declines of its close: {declines or 'none'}.",
        identifiers={"asset": workspace.goal.symbol, **_training_round(workspace)},
        metrics={
            "observations": len(bars),
            "total_return": statistics.total_return,
            "annualized_return": statistics.annualized_return,
            "annualized_volatility": statistics.annualized_volatility,
            "max_drawdown": statistics.max_drawdown,
        },
    )


def study_expression(
    workspace: ResearchWorkspace, *, expression: rules.Expression, forward_bars: int
) -> ToolObservation:
    """Describe a number or a condition on the training bars, before any rule is backtested.

    A number reports its distribution; a condition reports how often it starts to hold and the
    return from the next open to the close forward_bars later, beside that return from every bar.
    """

    kind = rules.kind(expression)
    try:
        rules.validate(expression, kind)
        data = _with_market_closes(workspace, (expression,))
        bars = training_bars(data, workspace.round)
        values = pd.Series(rules.Evaluator(bars).value(expression), index=bars.index)
    except rules.RuleError as error:
        return ToolObservation.rejected(str(error))
    except MarketDataDownloadError:
        return ToolObservation.error("The VIX or 10-year yield download failed.")
    identifiers = {"kind": kind, **_training_round(workspace)}
    if kind == "number":
        known = values.dropna()
        if known.empty:
            return ToolObservation.rejected("The expression has no value in training.")
        quantiles = known.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        return ToolObservation.success(
            f"Described the expression over {len(known)} training bars.",
            identifiers=identifiers,
            metrics={
                "known_bars": len(known),
                **{f"p{round(q * 100)}": float(v) for q, v in quantiles.items()},
                "mean": float(known.mean()),
                "latest": float(known.iloc[-1]),
            },
        )
    holds = values.eq(1.0)
    starts = holds & ~holds.shift(1, fill_value=False)
    forward = bars["close"].shift(-forward_bars) / bars["open"].shift(-1) - 1
    after = forward[starts].dropna()
    return ToolObservation.success(
        f"The condition held on {int(holds.sum())} of {int(values.notna().sum())} known "
        f"training bars and started {int(starts.sum())} times.",
        identifiers=identifiers,
        metrics={
            "bars_held": int(holds.sum()),
            "starts": int(starts.sum()),
            "share_held": float(holds.sum() / max(int(values.notna().sum()), 1)),
            "forward_bars": forward_bars,
            "mean_forward_return_after_start": float(after.mean()) if len(after) else None,
            "share_positive_after_start": float((after > 0).mean()) if len(after) else None,
            "mean_forward_return_all_bars": float(forward.mean()),
        },
    )


def run_training_backtest(
    workspace: ResearchWorkspace,
    *,
    strategy_name: StrategyName,
    rule: RuleConfig | None = None,
    hypothesis: str | None = None,
) -> ToolObservation:
    """Evaluate one strategy on the training bars only; the test bars stay unseen."""

    if strategy_name not in workspace.goal.allowed_strategies:
        return ToolObservation.rejected("The strategy is not allowed by the confirmed goal.")
    if strategy_name in INTRADAY_RSI_VARIANTS and not any(
        item.strategy_name == INTRADAY_RSI_BASELINE for item in workspace.candidates
    ):
        return ToolObservation.rejected("Train intraday_rsi first for a matched comparison.")
    if rule is not None and not rule.exits_read_the_position:
        return ToolObservation.rejected(
            "Each exit needs a stop: a condition on entry_price, bars_held, high_since_entry, "
            "low_since_entry, or at_entry."
        )
    config = rule or IntradayRsiConfig(policy=strategy_name)
    fingerprint = backtest_fingerprint(config)
    if workspace.candidate(fingerprint) is not None:
        return ToolObservation.rejected("This exact strategy already has a training evaluation.")
    try:
        data = _with_market_closes(workspace, () if rule is None else rule.conditions)
        evidence = _training_evidence(workspace, data, config)
    except MarketDataDownloadError:
        return ToolObservation.error("The VIX or 10-year yield download failed.")
    except ValueError as error:
        return ToolObservation.rejected(f"The strategy cannot trade the training bars: {error}")
    candidate = CandidateRecord(
        fingerprint=fingerprint,
        strategy_name=strategy_name,
        parameters=strategy_parameters(config),
        hypothesis=hypothesis,
        round=workspace.round,
        **evidence,
    )
    training = candidate.training
    if rule is not None and not training.metrics.trade_count:
        return ToolObservation.rejected(
            "The rule never traded on the training bars, so it tests nothing."
        )
    workspace.candidates.append(candidate)
    return ToolObservation.success(
        "Backtested the strategy on the training bars; the test bars stay unseen.",
        identifiers={
            "fingerprint": fingerprint,
            "strategy_name": strategy_name,
            **_training_round(workspace),
        },
        metrics={
            **asdict(training.metrics),
            "mean_exposure": training.mean_exposure,
            **candidate.training_halves,
        },
    )


def propose_candidate(
    workspace: ResearchWorkspace, *, selected_fingerprint: str, rationale: str
) -> ToolObservation:
    """Hand one trained candidate to the Critic, who reviews it before the test bars open."""

    if workspace.candidate(selected_fingerprint) is None:
        return ToolObservation.rejected("The selected fingerprint has no training evaluation.")
    workspace.lock_rounds.append(
        LockRound(
            round=workspace.round, selected_fingerprint=selected_fingerprint, rationale=rationale
        )
    )
    workspace.active_agent = "critic"
    return ToolObservation.success(
        "The candidate was proposed; the Critic reviews its training evidence before the lock.",
        identifiers={"fingerprint": selected_fingerprint, "round": str(workspace.round)},
    )


def lock_accepted_candidate(workspace: ResearchWorkspace) -> None:
    """Lock the candidate the Critic accepted and record its round's test in the journal."""

    fingerprint = workspace.lock_rounds[-1].selected_fingerprint
    workspace.journal.append(
        ToolCallRecord(
            at=datetime.now(UTC),
            step=workspace.agent_steps,
            tool_name="test_locked_candidate",
            arguments={"selected_fingerprint": fingerprint},
            observation=test_locked_candidate(workspace, selected_fingerprint=fingerprint),
        )
    )


def test_locked_candidate(
    workspace: ResearchWorkspace, *, selected_fingerprint: str
) -> ToolObservation:
    """Irreversibly lock one candidate for the round and test it on the round's window.

    An earlier round then opens the next: the window joins the training bars and every candidate
    is retrained on them. The last round's lock ends the research: the locked candidates of all
    rounds are traded across their windows.
    """

    data, goal, round = workspace.aligned_data, workspace.goal, workspace.round
    config = workspace.candidate(selected_fingerprint).config
    trading = {"costs": goal.costs, "direction": goal.direction}
    test = run_window_test(data, config, round=round, **trading)
    workspace.round_locks.append(
        RoundLock(
            round=round, fingerprint=selected_fingerprint, test=SegmentRecord.from_result(test)
        )
    )
    metrics = {**asdict(test.metrics), "mean_exposure": test.mean_exposure}
    if round < workspace.rounds:
        workspace.candidates = [
            candidate.model_copy(update=_training_evidence(workspace, data, candidate.config))
            for candidate in workspace.candidates
        ]
        summary = (
            f"Round {round} locked its candidate and tested it; round {workspace.round} trains on "
            "its test bars too."
        )
    else:
        locked = [workspace.candidate(lock.fingerprint).config for lock in workspace.round_locks]
        walk_forward = run_walk_forward(data, locked, **trading)
        workspace.walk_forward = SegmentRecord.from_result(walk_forward)
        metrics |= {
            f"walk_forward_{name}": value for name, value in asdict(walk_forward.metrics).items()
        }
        summary = (
            "The last round locked its candidate; the study's walk-forward across every round is "
            "complete."
        )
    return ToolObservation.success(
        summary,
        identifiers={
            "fingerprint": selected_fingerprint,
            "strategy_name": strategy_name(config),
            "segment": "test",
            "round": str(round),
        },
        metrics=metrics,
    )


def analyze_drawdown(workspace: ResearchWorkspace, *, result: str) -> ToolObservation:
    """Date the deepest fall of a candidate's training result or of the walk-forward."""

    if result == "walk_forward":
        if workspace.walk_forward is None:
            return ToolObservation.rejected("The walk-forward opens with the last round's lock.")
        identifiers = {"fingerprint": workspace.locked_fingerprint, "segment": "walk_forward"}
        drawdown = workspace.walk_forward.drawdown
    else:
        candidate = workspace.candidate(result)
        if candidate is None:
            return ToolObservation.rejected("The fingerprint has no training evaluation.")
        identifiers = {"fingerprint": result, "segment": "training"}
        drawdown = candidate.training.drawdown
    recovery = drawdown.recovery_date
    return ToolObservation.success(
        f"Peak {drawdown.peak_date.date()}, trough {drawdown.trough_date.date()}, "
        + ("not recovered." if recovery is None else f"recovered {recovery.date()}."),
        identifiers=identifiers,
        metrics={
            "max_drawdown": drawdown.max_drawdown,
            "underwater_bars": drawdown.underwater_bars,
        },
    )


def _training_round(workspace: ResearchWorkspace) -> dict[str, str]:
    return {"segment": "training", "round": str(workspace.round)}


def _training_evidence(
    workspace: ResearchWorkspace, data: AlignedMarketData, config: StrategyConfig
) -> dict[str, object]:
    """A strategy's record of the round's training bars, and both halves of them beside holding."""

    goal = workspace.goal
    training = run_training(
        data, config, round=workspace.round, costs=goal.costs, direction=goal.direction
    )
    return {
        "training": SegmentRecord.from_result(training),
        "training_halves": {
            **_half_returns("strategy", training.equity_curve),
            **_half_returns("buy_and_hold", training.asset_buy_and_hold_equity_curve),
        },
    }


def _half_returns(name: str, equity: pd.Series) -> dict[str, float]:
    """Returns over the first and second half of the training bars, to show whether a result
    holds through the whole segment or comes from one stretch of it."""
    middle = float(equity.iloc[len(equity) // 2 - 1])
    return {
        f"{name}_first_half_return": middle - 1.0,
        f"{name}_second_half_return": float(equity.iloc[-1]) / middle - 1.0,
    }


def _with_market_closes(
    workspace: ResearchWorkspace, expressions: tuple[rules.Expression, ...]
) -> AlignedMarketData:
    """The study's data with the VIX and 10-year yield closes, downloaded and frozen into the
    snapshot the first time an expression reads them."""

    data = workspace.aligned_data
    bars = data.asset.bars
    if rules.MARKET_FIELDS[0] in bars or not any(
        rules.reads(expression, rules.MARKET_FIELDS) for expression in expressions
    ):
        return data
    sessions = bar_sessions(bars)
    closes = market_closes(workspace.context.provider, sessions[0].date(), sessions[-1].date())
    data = _with_bars(data, with_market_closes(bars, closes))
    workspace.store_market_data(data)
    return data


def _with_bars(data: AlignedMarketData, bars: pd.DataFrame) -> AlignedMarketData:
    return replace(data, asset=replace(data.asset, bars=bars))
