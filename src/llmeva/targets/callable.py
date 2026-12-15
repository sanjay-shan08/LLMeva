"""Target adapter wrapping arbitrary Python functions, RAG pipelines, or agents."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from llmeva.models import TargetResponse, TokenUsage
from llmeva.targets.base import BaseTarget, TargetError


def _accepts_var_kwargs(fn: Callable[..., Any]) -> tuple[bool, set[str]]:
    """Inspect a callable's signature to determine accepted keyword arguments."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False, set()

    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    named = {
        name
        for name, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return has_var_kw, named


def _normalize_contexts(raw_contexts: Any) -> list[str]:
    """Normalize contexts returned from a callable into a list of strings."""
    if raw_contexts is None:
        return []
    if isinstance(raw_contexts, str):
        return [raw_contexts]
    if isinstance(raw_contexts, list):
        return [str(item) for item in raw_contexts]
    raise TargetError(
        f"CallableTarget 'contexts' must be a list of strings or string, got {type(raw_contexts).__name__}."
    )


def _normalize_callable_result(result: Any) -> TargetResponse:
    """Convert a callable's return value (str, dict, or TargetResponse) to TargetResponse."""
    if isinstance(result, TargetResponse):
        return result
    if isinstance(result, str):
        return TargetResponse(output=result)
    if isinstance(result, dict):
        output = result.get("output")
        if output is None:
            for alt_key in ("answer", "response", "text"):
                if alt_key in result and result[alt_key] is not None:
                    output = result[alt_key]
                    break
        if output is None:
            raise TargetError(
                "CallableTarget dict return value must include 'output' (or 'answer'/'response'/'text')."
            )

        raw_usage = result.get("token_usage")
        usage: TokenUsage | None = None
        if isinstance(raw_usage, TokenUsage):
            usage = raw_usage
        elif isinstance(raw_usage, dict):
            usage = TokenUsage.model_validate(raw_usage)

        return TargetResponse(
            output=str(output),
            contexts=_normalize_contexts(result.get("contexts")),
            latency_ms=float(result.get("latency_ms", 0.0)),
            token_usage=usage,
            raw=result,
            error=result.get("error"),
        )

    raise TargetError(
        f"CallableTarget expected str, dict, or TargetResponse; got {type(result).__name__}."
    )


class CallableTarget(BaseTarget):
    """Wrap any sync or async Python function, RAG pipeline, or agent."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
    ) -> None:
        if not callable(fn):
            raise TypeError("CallableTarget requires a callable object.")
        inferred_name = name or getattr(fn, "__name__", None) or "callable-target"
        super().__init__(name=inferred_name)
        self.fn = fn
        self._has_var_kw, self._accepted_kw = _accepts_var_kwargs(fn)

    async def _generate(self, prompt: str, **kwargs: Any) -> TargetResponse:
        call_kwargs = (
            kwargs
            if self._has_var_kw
            else {k: v for k, v in kwargs.items() if k in self._accepted_kw}
        )
        try:
            result = self.fn(prompt, **call_kwargs)
            if inspect.isawaitable(result):
                result = await result
        except TargetError:
            raise
        except Exception as exc:
            raise TargetError(f"CallableTarget '{self.name}' raised {type(exc).__name__}: {exc}") from exc

        return _normalize_callable_result(result)
