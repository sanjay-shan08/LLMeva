"""Native Ollama HTTP target adapter."""

from __future__ import annotations

from typing import Any, Literal

import httpx

from llmeva.models import TargetResponse, TokenUsage
from llmeva.targets.base import BaseTarget, TargetError, post_json


class OllamaTarget(BaseTarget):
    """Evaluate a local model served by Ollama (`/api/chat` or `/api/generate`)."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434",
        mode: Literal["chat", "generate"] = "chat",
        system_prompt: str | None = None,
        options: dict[str, Any] | None = None,
        timeout: float = 60.0,
        name: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(name=name or f"ollama:{model}")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.mode = mode
        self.system_prompt = system_prompt
        self.options = dict(options) if options else {}
        self.timeout = timeout
        self._client = client

    async def _generate(self, prompt: str, **kwargs: Any) -> TargetResponse:
        system_prompt = kwargs.get("system_prompt", self.system_prompt)
        options = {**self.options, **kwargs.get("options", {})}

        if self.mode == "chat":
            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "stream": False,
            }
            if options:
                payload["options"] = options

            data = await post_json(
                f"{self.base_url}/api/chat",
                payload,
                timeout=self.timeout,
                client=self._client,
                provider_name="Ollama",
            )
            message = data.get("message")
            if not isinstance(message, dict) or "content" not in message:
                raise TargetError("Ollama /api/chat response missing 'message.content'.")
            output = str(message["content"])
        else:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
            }
            if system_prompt:
                payload["system"] = system_prompt
            if options:
                payload["options"] = options

            data = await post_json(
                f"{self.base_url}/api/generate",
                payload,
                timeout=self.timeout,
                client=self._client,
                provider_name="Ollama",
            )
            if "response" not in data:
                raise TargetError("Ollama /api/generate response missing 'response'.")
            output = str(data["response"])

        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        completion_tokens = int(data.get("eval_count") or 0)
        usage = (
            TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
            if (prompt_tokens > 0 or completion_tokens > 0)
            else None
        )

        return TargetResponse(
            output=output,
            token_usage=usage,
            raw=data,
        )
