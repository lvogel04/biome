from collections.abc import Iterable
from typing import Literal, TypeVar

import anthropic
from anthropic.types import Message, MessageParam
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

Effort = Literal["low", "medium", "high", "xhigh", "max"]

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_MAX_TOKENS = 16000


class ClaudeResponseError(Exception):
    def __init__(self, message: str, response: Message):
        super().__init__(message)
        self.response = response


class AnthropicClient:
    """Thin wrapper around the Anthropic SDK"""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_retries: int = 2,
        timeout: float = 600.0,
    ):
        self.client = anthropic.Anthropic(max_retries=max_retries, timeout=timeout)
        self.model = model
        self.max_tokens = max_tokens

    def generate(
        self,
        messages: Iterable[MessageParam],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        effort: Effort | None = None,
    ) -> str:
        """Return the model's text reply."""
        response = self.client.messages.create(
            **self._request_kwargs(messages, system, model, max_tokens, effort)
        )
        self._check_stop_reason(response)
        return "".join(block.text for block in response.content if block.type == "text")

    def generate_structured(
        self,
        messages: Iterable[MessageParam],
        output_schema: type[T],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        effort: Effort | None = None,
    ) -> T:
        """Return the reply parsed and validated as an instance of `output_schema`."""
        response = self.client.messages.parse(
            **self._request_kwargs(messages, system, model, max_tokens, effort),
            output_format=output_schema,
        )
        self._check_stop_reason(response)
        if response.parsed_output is None:
            raise ClaudeResponseError(
                "Response contained no structured output", response
            )
        return response.parsed_output

    def _request_kwargs(
        self,
        messages: Iterable[MessageParam],
        system: str | None,
        model: str | None,
        max_tokens: int | None,
        effort: Effort | None,
    ) -> dict:
        kwargs: dict = {
            "model": model or self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "messages": list(messages),
        }
        # Only send optional params that were set; never send None to the API.
        if system is not None:
            kwargs["system"] = system
        if effort is not None:
            kwargs["output_config"] = {"effort": effort}
        return kwargs

    @staticmethod
    def _check_stop_reason(response: Message) -> None:
        if response.stop_reason == "max_tokens":
            raise ClaudeResponseError(
                "Response was truncated at max_tokens; raise max_tokens", response
            )
        if response.stop_reason == "refusal":
            details = response.stop_details
            category = details.category if details else None
            raise ClaudeResponseError(
                f"Model refused the request (category={category})", response
            )
