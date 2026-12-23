"""Construction of the project's shared chat model."""

from typing import Any

import httpx2
from langchain_core.language_models import LanguageModelInput
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import BaseChatOpenAI
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from tragent.config import Settings

# Provider failures that may succeed on a later attempt; other errors are bugs or bad requests.
TRANSIENT_MODEL_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
    # A streamed reply arrives outside the SDK's error wrapping, so a connection lost midway
    # surfaces as httpx2's own errors: dropped, timed out, or closed before the reply ended.
    httpx2.NetworkError,
    httpx2.TimeoutException,
    httpx2.RemoteProtocolError,
)


class ReasoningChatDeepSeek(ChatDeepSeek):
    """ChatDeepSeek that sends every reply's reasoning_content back, as thinking mode requires."""

    def _get_request_payload(
        self, input_: LanguageModelInput, *, stop: list[str] | None = None, **kwargs: Any
    ) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        messages = self._convert_input(input_).to_messages()
        for sent, message in zip(payload["messages"], messages, strict=True):
            if sent["role"] == "assistant":
                sent["reasoning_content"] = message.additional_kwargs.get("reasoning_content", "")
        return payload


def build_llm(settings: Settings) -> BaseChatOpenAI:
    """Build one stateless model for both Agents, through DeepSeek's integration for its models."""
    options: dict[str, Any] = {
        "api_key": settings.llm_api_key.get_secret_value(),
        "model": settings.llm_model,
        "streaming": True,
        # The provider defaults to its deepest "max" reasoning, which dominates every run's time.
        "reasoning_effort": "high",
        # Compatible endpoints only report token usage in a stream when asked to.
        "stream_usage": True,
        "timeout": 180,
        # Each caller retries its whole call instead: a stream that drops midway is beyond the
        # SDK's own retries, and two layers would multiply the attempts.
        "max_retries": 0,
    }
    if settings.llm_model.startswith("deepseek"):
        return ReasoningChatDeepSeek(api_base=str(settings.llm_base_url), **options)
    return ChatOpenAI(base_url=str(settings.llm_base_url), **options)
