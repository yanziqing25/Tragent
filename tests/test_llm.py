"""Exercise the shared model construction and goal parser contract."""

import json
from typing import Any

import httpx2
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI

from tragent.config import Settings
from tragent.research.agent.goal import _PARSE, _invoke_goal
from tragent.research.agent.models import GoalDraft
from tragent.research.llm import ReasoningChatDeepSeek, build_llm


def test_the_model_streams_and_leaves_retries_to_its_callers(settings: Settings) -> None:
    model = build_llm(settings)
    assert model.streaming is True
    assert model.root_client.max_retries == 0


@pytest.mark.parametrize(
    ("name", "integration"),
    [
        ("deepseek-flash", ReasoningChatDeepSeek),
        ("kimi-k3", ChatOpenAI),
        ("gpt-5.6-terra", ChatOpenAI),
    ],
)
def test_each_model_uses_its_providers_integration(
    settings: Settings, name: str, integration: type
) -> None:
    model = build_llm(
        settings.model_copy(
            update={"llm_model": name, "llm_base_url": "https://provider.example/v1"}
        )
    )

    assert type(model) is integration
    assert model.model_name == name
    assert str(model.root_client.base_url).startswith("https://provider.example/v1")


def test_the_goal_parser_asks_for_one_json_object_over_chat_completions(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[dict[str, Any]] = []

    def send(client: httpx2.Client, request: httpx2.Request, **kwargs: Any) -> httpx2.Response:
        requests.append(json.loads(request.content))
        assert request.url.path == "/v1/chat/completions"
        body = {
            "id": "chatcmpl_test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "delta": {"role": "assistant", "content": '{"symbol": "AAPL"}'},
                }
            ],
        }
        return httpx2.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=f"data: {json.dumps(body)}\n\ndata: [DONE]\n\n",
            request=request,
        )

    monkeypatch.setattr(httpx2.Client, "send", send)

    draft = _invoke_goal(build_llm(settings), _PARSE, {"request": "Research AAPL."}, "goal_parser")

    assert draft == GoalDraft(symbol="AAPL")
    (sent,) = requests
    assert sent["response_format"] == {"type": "json_object"}
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assert not {"tools", "tool_choice"} & sent.keys()


def test_deepseek_gets_each_replys_reasoning_back(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    requests: list[dict[str, Any]] = []

    def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> str:
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        body = {
            "id": "chatcmpl_test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "deepseek-flash",
            "choices": [choice],
        }
        return f"data: {json.dumps(body)}\n\n"

    def send(client: httpx2.Client, request: httpx2.Request, **kwargs: Any) -> httpx2.Response:
        requests.append(json.loads(request.content))
        content = (
            chunk({"role": "assistant", "reasoning_content": "Think "})
            + chunk({"reasoning_content": "twice."})
            + chunk({"content": "Done."}, "stop")
            + "data: [DONE]\n\n"
        )
        return httpx2.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=content, request=request
        )

    monkeypatch.setattr(httpx2.Client, "send", send)
    model = build_llm(settings.model_copy(update={"llm_model": "deepseek-flash"}))

    reply = model.invoke("First question")
    model.invoke(
        [
            HumanMessage("First question"),
            reply,
            HumanMessage("Second question"),
            AIMessage("A reply without reasoning."),
            HumanMessage("Third question"),
        ]
    )

    assert reply.additional_kwargs["reasoning_content"] == "Think twice."
    first, thought, second, unthought, third = requests[1]["messages"]
    assert thought["reasoning_content"] == "Think twice."
    assert unthought["reasoning_content"] == ""
    assert not {"reasoning_content"} & (set(first) | set(second) | set(third))
