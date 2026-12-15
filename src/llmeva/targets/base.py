"""Base target protocol, shared HTTP helper, and target exceptions."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any

import httpx

from llmeva.models import TargetResponse


class TargetError(Exception):
    """Raised when a target adapter fails to produce a valid response."""


class BaseTarget(ABC):
    """Abstract interface for any LLM, local model server, or Python pipeline under test."""

    name: str

    def __init__(self, name: str | None = None) -> None:
        self.name = name or self.__class__.__name__

    async def generate(self, prompt: str, **kwargs: Any) -> TargetResponse:
        """Generate a normalized TargetResponse and populate latency_ms if unset."""
        start = time.perf_counter()
        response = await self._generate(prompt, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if response.latency_ms == 0.0:
            response = response.model_copy(update={"latency_ms": round(elapsed_ms, 3)})
        return response

    def generate_sync(self, prompt: str, **kwargs: Any) -> TargetResponse:
        """Synchronous convenience wrapper around generate()."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.generate(prompt, **kwargs))
        raise TargetError(
            "generate_sync() cannot be called inside an active event loop; await generate() instead."
        )

    @abstractmethod
    async def _generate(self, prompt: str, **kwargs: Any) -> TargetResponse:
        """Provider-specific generation implementation."""


async def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
    client: httpx.AsyncClient | None = None,
    provider_name: str = "HTTP target",
) -> dict[str, Any]:
    """Send an async JSON POST request and return the decoded JSON object."""
    try:
        if client is not None:
            response = await client.post(url, json=payload, headers=headers, timeout=timeout)
        else:
            async with httpx.AsyncClient(timeout=timeout) as owned_client:
                response = await owned_client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPStatusError as exc:
        body = exc.response.text[:300]
        raise TargetError(
            f"{provider_name} returned HTTP {exc.response.status_code}: {body}"
        ) from exc
    except httpx.HTTPError as exc:
        raise TargetError(f"{provider_name} request failed: {exc}") from exc
    except ValueError as exc:
        raise TargetError(f"{provider_name} returned invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise TargetError(
            f"{provider_name} expected a JSON object response, got {type(data).__name__}."
        )
    return data
