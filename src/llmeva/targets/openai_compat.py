"""OpenAI-compatible HTTP target adapter (vLLM, LM Studio, llama.cpp, etc.)."""

from __future__ import annotations

from typing import Any

import httpx

from llmeva.models import TargetResponse, TokenUsage
from llmeva.targets.base import BaseTarget, TargetError, post_json


class OpenAICompatibleTarget(BaseTarget):
    """Target adapter for OpenAI-compatible `/v1/chat/completions` endpoints."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:8000/v1",
        api_key: str | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout: float = 60.0,
        name: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(name=name or f"openai-compat:{model}")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = dict(extra_body) if extra_body else {}
        self.timeout = timeout
        self._client = client

    async def _generate(self, prompt: str, **kwargs: Any) -> TargetResponse:
        system_prompt = kwargs.get("system_prompt", self.system_prompt)
        temperature = kwargs.get("temperature", self.temperature)
        max_tokens = kwargs.get("max_tokens", self.max_tokens)

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            **self.extra_body,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if "response_format" in kwargs and kwargs["response_format"] is not None:
            payload["response_format"] = kwargs["response_format"]

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        data = await post_json(
            f"{self.base_url}/chat/completions",
            payload,
            headers=headers,
            timeout=self.timeout,
            client=self._client,
            provider_name="OpenAICompatible",
        )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise TargetError("OpenAICompatible response missing non-empty 'choices'.")
        first_message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(first_message, dict) or first_message.get("content") is None:
            raise TargetError("OpenAICompatible response choice missing 'message.content'.")

        usage_raw = data.get("usage")
        usage: TokenUsage | None = None
        if isinstance(usage_raw, dict):
            usage = TokenUsage(
                prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
                completion_tokens=int(usage_raw.get("completion_tokens") or 0),
                total_tokens=int(usage_raw.get("total_tokens") or 0),
            )

        return TargetResponse(
            output=str(first_message["content"]),
            token_usage=usage,
            raw=data,
        )
