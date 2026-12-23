"""Durable workspace checkpoints rehydrate deterministically without provider access."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, date, datetime
from unittest.mock import MagicMock
from uuid import uuid4

import pandas as pd
from conftest import make_goal, moving_average_rule

from tragent.quant.market_data import MarketDataDownloadError
from tragent.research.agent.market_snapshot import MARKET_DATA_FILENAME
from tragent.research.agent.models import (
    AgentBudget,
    MarketContextEvidence,
    ToolObservation,
)
from tragent.research.agent.state import GraphState
from tragent.research.agent.strategy_study import (
    calculate_asset_statistics,
    get_market_data,
    run_training_backtest,
)
from tragent.research.agent.strategy_study import test_locked_candidate as lock_round
from tragent.research.agent.workspace import (
    ResearchGraphContext,
    ResearchWorkspace,
    ToolCallRecord,
)


class FakeProvider:
    """Daily bars by symbol, or the error a download raises."""

    def __init__(self, outcomes: Mapping[str, pd.DataFrame | Exception]) -> None:
        self.outcomes = dict(outcomes)
        self.calls: list[str] = []

    def get_daily_bars(self, symbol: str, _start_date: date, _end_date: date) -> pd.DataFrame:
        self.calls.append(symbol)
        outcome = self.outcomes[symbol]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class NeverProvider:
    def get_daily_bars(self, *_args: object) -> pd.DataFrame:
        raise AssertionError("workspace rehydration must not access the market-data provider")


_GOAL = make_goal(end_date=date(2024, 2, 20), max_drawdown_limit=0.99)


def _bars(scale: float) -> pd.DataFrame:
    closes = [scale * (100.0 + offset * 0.35 + (offset % 5) * 0.6) for offset in range(40)]
    opens = [close * (1.004 if offset % 2 == 0 else 0.996) for offset, close in enumerate(closes)]
    return pd.DataFrame(
        {
            "open": opens,
            "high": [max(open_price, close) + scale for open_price, close in zip(opens, closes)],
            "low": [min(open_price, close) - scale for open_price, close in zip(opens, closes)],
            "close": closes,
            "volume": [1_000.0 + offset * 10.0 for offset in range(40)],
        },
        index=pd.date_range("2024-01-01", periods=40, freq="D"),
    )


def bound(workspace: ResearchWorkspace, provider: object, artifacts: str) -> ResearchWorkspace:
    return workspace.bind(
        ResearchGraphContext(
            provider=provider, minute_bars=provider, artifacts=artifacts, retriever=MagicMock()
        )
    )


def _record(
    workspace: ResearchWorkspace,
    tool_name: str,
    observation: ToolObservation,
    **arguments: object,
) -> None:
    workspace.agent_steps += 1
    workspace.tool_calls += 1
    workspace.journal.append(
        ToolCallRecord(
            at=datetime(2026, 1, 2, tzinfo=UTC),
            step=workspace.agent_steps,
            tool_name=tool_name,
            arguments=arguments,
            observation=observation,
        )
    )


def _graph_state(workspace: ResearchWorkspace) -> GraphState:
    return GraphState(
        thread_id=str(uuid4()),
        user_id=1,
        request=workspace.goal.objective,
        reference_date=date(2026, 7, 13),
        status="running",
        cost_defaults=workspace.goal.costs,
        budget=workspace.budget,
        workspace=workspace,
    )


def _restored(state: GraphState, provider: object, artifacts: str) -> ResearchWorkspace:
    durable = GraphState.model_validate(state.model_dump(mode="json")).workspace
    assert durable is not None
    return bound(durable, provider, artifacts)


def test_workspace_round_trip_restores_complete_quant_state_without_side_effects(
    object_store: dict[str, bytes],
) -> None:
    artifacts = f"research/{uuid4()}"
    provider = FakeProvider({"AAPL": _bars(1.0), "SPY": _bars(2.0)})
    source = bound(ResearchWorkspace(goal=_GOAL, budget=AgentBudget()), provider, artifacts)
    _record(source, "get_market_data", get_market_data(source))
    fingerprints = []
    for windows in ((2, 3), (3, 5)):
        observation = run_training_backtest(
            source,
            strategy_name="rule",
            rule=moving_average_rule(*windows),
            hypothesis="Trends persist.",
        )
        fingerprints.append(observation.identifiers["fingerprint"])
    for _ in range(source.rounds):
        assert lock_round(source, selected_fingerprint=fingerprints[0]).status == "success"
    evidence = MarketContextEvidence(
        id="sec-source-1",
        source_type="official",
        source="SEC",
        title="10-Q",
        excerpt="Bounded filing evidence.",
        published_at="2024-02-01",
        url="https://www.sec.gov/example",
    )
    found = ToolObservation.success("Found by source: sec 1.", evidence=(evidence,))
    _record(source, "search_market_context", found, official="risks")

    restored = _restored(_graph_state(source), NeverProvider(), artifacts)

    assert list(object_store) == [f"{artifacts}/{MARKET_DATA_FILENAME}"]
    assert restored.model_dump() == source.model_dump()
    assert restored.phase == "locked"
    assert restored.locked_fingerprint == fingerprints[0]
    assert [candidate.fingerprint for candidate in restored.candidates] == fingerprints
    assert restored.retrieved_evidence == {evidence.id: evidence}
    for name in ("asset", "benchmark"):
        ours, theirs = (getattr(item.aligned_data, name) for item in (restored, source))
        assert ours.symbol == theirs.symbol
        pd.testing.assert_frame_equal(ours.bars, theirs.bars, check_freq=False)


def test_a_failed_download_is_tried_once_more_after_a_restart_then_ends_the_study() -> None:
    artifacts = f"research/{uuid4()}"
    provider = FakeProvider({"AAPL": MarketDataDownloadError("unavailable")})
    source = bound(ResearchWorkspace(goal=_GOAL, budget=AgentBudget()), provider, artifacts)

    first = get_market_data(source)
    _record(source, "get_market_data", first)
    restored = _restored(_graph_state(source), provider, artifacts)
    second = get_market_data(restored)

    assert (first.status, second.status) == ("error", "error")
    assert source.result is None
    assert restored.result is not None
    assert (restored.result.status, restored.result.stop_reason) == (
        "failed",
        "market_data_download_failed",
    )
    assert restored.active_agent is None
    assert provider.calls == ["AAPL", "AAPL"]


def test_statistics_describe_the_training_bars_the_snapshot_holds() -> None:
    artifacts = f"research/{uuid4()}"
    provider = FakeProvider({"AAPL": _bars(1.0), "SPY": _bars(2.0)})
    source = bound(ResearchWorkspace(goal=_GOAL, budget=AgentBudget()), provider, artifacts)
    get_market_data(source)
    restored = _restored(_graph_state(source), NeverProvider(), artifacts)

    assert calculate_asset_statistics(restored) == calculate_asset_statistics(source)
