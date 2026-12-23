"""Chat models that answer as a test scripts them, and one study they can play."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import pandas as pd
from conftest import moving_average_parameters
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from pydantic import PrivateAttr

GOAL = {
    "symbol": "AAPL",
    "bar_interval": "1d",
    "start_date": "2024-01-01",
    "end_date": "2024-01-30",
    "allowed_strategies": ["rule"],
    "benchmark_symbol": "SPY",
}


class GoalModel(ChatOpenAI):
    """Answers each goal request with the next reply: a draft, a raw text, or an error it raises."""

    _replies: list[object] = PrivateAttr()
    _requests: list[list[BaseMessage]] = PrivateAttr(default_factory=list)

    def __init__(self, *replies: dict[str, object] | str | Exception) -> None:
        super().__init__(api_key="test-llm-key", model="test-model", use_responses_api=False)
        self._replies = list(replies)

    @property
    def requests(self) -> list[list[BaseMessage]]:
        return self._requests

    def _generate(self, messages: list[BaseMessage], *_args: object, **kwargs: Any) -> ChatResult:
        assert kwargs["response_format"] == {"type": "json_object"}
        self._requests.append(messages)
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return _result(AIMessage(reply if isinstance(reply, str) else json.dumps(reply)))


@dataclass(frozen=True)
class Turn:
    """What an Agent sees as it decides its next Tool call."""

    # The Tools this step offers.
    tools: tuple[str, ...]
    rules: str
    # The state at the end of the system prompt.
    state: dict[str, Any]
    # The message that opened the conversation, and the Tool results since.
    opening: dict[str, Any]
    results: list[dict[str, Any]]
    messages: list[BaseMessage]


# Decides an Agent's next Tool call and its arguments, or its whole reply.
type Policy = Callable[[Turn], tuple[str, dict[str, object]] | AIMessage]


class AgentModel(GoalModel):
    """A goal model that also plays both Agents, each by its own policy."""

    _policies: dict[str, Policy] = PrivateAttr()
    _tools: tuple[str, ...] = PrivateAttr(default=())
    _turns: dict[str, list[Turn]] = PrivateAttr()

    def __init__(self, goal: dict[str, object], *, research: Policy, critic: Policy) -> None:
        super().__init__(goal)
        self._policies = {"research": research, "critic": critic}
        self._turns = {"research": [], "critic": []}

    @property
    def turns(self) -> dict[str, list[Turn]]:
        return self._turns

    def bind_tools(self, tools: list[BaseTool], **settings: Any) -> AgentModel:
        assert settings["parallel_tool_calls"] is False
        self._tools = tuple(tool.name for tool in tools)
        return self

    def _generate(self, messages: list[BaseMessage], *args: object, **kwargs: Any) -> ChatResult:
        if "response_format" in kwargs:
            return super()._generate(messages, *args, **kwargs)
        rules, state = messages[0].text.rsplit("\n\n", 1)
        (state,) = json.loads(state).values()
        opening = next(message for message in messages if isinstance(message, HumanMessage))
        turn = Turn(
            tools=self._tools,
            rules=rules,
            state=state,
            opening=json.loads(opening.text),
            results=[json.loads(item.text) for item in messages if isinstance(item, ToolMessage)],
            messages=list(messages),
        )
        agent = "research" if "confirmed_research_goal" in turn.opening else "critic"
        self._turns[agent].append(turn)
        decision = self._policies[agent](turn)
        if not isinstance(decision, AIMessage):
            name, arguments = decision
            call_id = f"{agent}-{len(self._turns[agent])}"
            decision = AIMessage("", tool_calls=[{"name": name, "args": arguments, "id": call_id}])
        return _result(decision)


def _result(message: AIMessage) -> ChatResult:
    return ChatResult(generations=[ChatGeneration(message=message)])


class DailyBars:
    """Daily bars a crossover trades better than holding does, after any error first."""

    def __init__(self, *errors: Exception) -> None:
        self.errors = list(errors)
        self.calls: list[str] = []

    def get_daily_bars(self, symbol: str, _start: date, _end: date) -> pd.DataFrame:
        if self.errors:
            raise self.errors.pop(0)
        self.calls.append(symbol)
        closes = [100.0 + offset + (offset % 4) for offset in range(21)]
        closes += [126.0, 130.0, 134.0, 138.0, 142.0, 132.0, 132.0, 132.0, 110.0]
        close = pd.Series(closes, index=pd.date_range("2024-01-01", periods=30, freq="D"))
        return pd.DataFrame(
            {"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1e3}
        )


def train(short: int, long: int) -> tuple[str, dict[str, object]]:
    return "run_training_backtest", {
        "strategy_name": "rule",
        "rule": moving_average_parameters(short, long),
        "hypothesis": "Trends persist.",
    }


def study(turn: Turn) -> tuple[str, dict[str, object]]:
    """Train one crossover, propose it in every round, and submit it after one context search."""

    candidates = turn.state["tested_candidates"]
    if "get_market_data" in turn.tools:
        return "get_market_data", {}
    if turn.state["phase"] == "researching":
        if not candidates:
            return train(2, 3)
        fingerprint = candidates[-1]["fingerprint"]
        return "propose_candidate", {"selected_fingerprint": fingerprint, "rationale": "The best."}
    if "submit_research_draft" not in turn.tools:
        return "search_market_context", dict.fromkeys(("official", "news", "community"), "Risks")
    return "submit_research_draft", {
        "outcome": "selected",
        "conclusion": "The frozen candidate beat holding the symbol.",
        "market_context_summary": "No source had relevant evidence.",
    }


def accept(turn: Turn) -> tuple[str, dict[str, object]]:
    return turn.tools[-1], {"verdict": "accept", "summary": "The evidence supports it."}
