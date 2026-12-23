"""Plain-JSON checkpoint State, workspace journal, and market-data snapshot tests."""

from __future__ import annotations

from datetime import UTC, date, datetime
from uuid import uuid4

import pandas as pd
import pytest
from conftest import make_goal
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from tragent.quant.models import AlignedMarketData, DataWarning, MarketData
from tragent.research.agent.events import activity
from tragent.research.agent.market_snapshot import load_market_data, save_market_data
from tragent.research.agent.models import AgentBudget, ToolObservation
from tragent.research.agent.state import GraphState
from tragent.research.agent.workspace import LockRound, ResearchWorkspace, ToolCallRecord


def _workspace(**work: object) -> ResearchWorkspace:
    return ResearchWorkspace(goal=make_goal(), budget=AgentBudget(), **work)


def _call(minute: int, tool_name: str, arguments: dict, **observation: object) -> ToolCallRecord:
    return ToolCallRecord(
        at=datetime(2026, 1, 2, 14, minute, tzinfo=UTC),
        step=minute,
        tool_name=tool_name,
        arguments=arguments,
        observation=ToolObservation(**{"status": "success", "summary": "Done."} | observation),
    )


def test_graph_state_round_trips_with_strict_msgpack_as_plain_json() -> None:
    workspace = _workspace(journal=[_call(1, "get_market_data", {})])
    state = GraphState(
        thread_id=str(uuid4()),
        user_id=1,
        request=workspace.goal.objective,
        reference_date=date(2026, 7, 13),
        status="running",
        cost_defaults=workspace.goal.costs,
        budget=workspace.budget,
        workspace=workspace,
    ).model_dump(mode="json")
    builder = StateGraph(GraphState)
    builder.add_node("adopt", lambda current: current.model_dump(mode="json"))
    builder.add_edge(START, "adopt")
    builder.add_edge("adopt", END)
    # A checkpoint of anything but plain JSON would not load.
    strict = JsonPlusSerializer(allowed_msgpack_modules=None)
    graph = builder.compile(checkpointer=InMemorySaver(serde=strict))
    config = {"configurable": {"thread_id": state["thread_id"]}}

    assert graph.invoke(state, config, durability="sync") == state
    assert graph.get_state(config).values == state


@pytest.mark.parametrize("minute", [False, True])
def test_market_data_snapshot_round_trips(minute: bool) -> None:
    index = pd.date_range("2024-01-01 14:30", periods=30, freq="min", tz="UTC")
    if not minute:
        index = pd.date_range("2024-01-01", periods=30, freq="D")
    close = pd.Series(range(100, 130), index=index, dtype=float)
    bars = pd.DataFrame({"open": close, "close": close, "event_flat": close > 110})
    original = AlignedMarketData(
        asset=MarketData("AAPL", bars),
        benchmark=None if minute else MarketData("SPY", bars[["open", "close"]] * 2),
        training_sessions=2 if minute else None,
        warnings=(DataWarning("alignment_removed", symbol="AAPL", count=1),),
    )

    save_market_data("research/t", original)
    rebuilt = load_market_data("research/t")

    pd.testing.assert_frame_equal(rebuilt.asset.bars, bars, check_freq=False)
    assert rebuilt.asset.symbol == "AAPL"
    if minute:
        assert rebuilt.benchmark is None
    else:
        pd.testing.assert_frame_equal(
            rebuilt.benchmark.bars, original.benchmark.bars, check_freq=False
        )
    assert rebuilt.training_sessions == original.training_sessions
    assert rebuilt.warnings == original.warnings


def test_activity_lists_successful_calls_of_both_agents_in_the_order_they_finished() -> None:
    expression = {"op": "gt", "args": ["close", {"op": "ts_mean", "args": ["close"], "window": 60}]}
    revision = "Test a slower cross, so the result is not a lucky window."
    workspace = _workspace(
        journal=[
            _call(1, "study_expression", {"expression": expression, "forward_bars": 5}),
            _call(2, "run_training_backtest", {"strategy_name": "rule"}, status="rejected"),
            _call(
                3,
                "run_training_backtest",
                {"strategy_name": "rule", "hypothesis": "Trends persist."},
                metrics={"total_return": 0.06},
            ),
            _call(4, "propose_candidate", {"rationale": "Best training return."}),
        ],
        lock_rounds=[
            LockRound(
                round=1,
                selected_fingerprint="f" * 64,
                rationale="Best training return.",
                journal=[
                    _call(
                        5,
                        "submit_lock_review",
                        {
                            "verdict": "revise",
                            "summary": "Too few trades.",
                            "required_revision": revision,
                        },
                        identifiers={"verdict": "revise"},
                    )
                ],
            )
        ],
    )

    items = activity(workspace)

    assert [(item.agent, item.tool_name) for item in items] == [
        ("research", "study_expression"),
        ("research", "run_training_backtest"),
        ("research", "propose_candidate"),
        ("critic", "submit_lock_review"),
    ]
    assert items[0].expression == expression
    assert items[1].text == "Trends persist." and items[1].metrics == {"total_return": 0.06}
    assert items[2].text == "Best training return."
    assert items[3].text == revision and items[3].identifiers == {"verdict": "revise"}
