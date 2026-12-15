"""Concrete judge adapters wrapping BaseTarget or Python callables."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from typing import Any

from llmeva.judges.base import BaseJudge, JudgeError
from llmeva.targets.base import BaseTarget, TargetError
from llmeva.targets.callable import _accepts_var_kwargs

DEFAULT_JSON_SYSTEM_PROMPT = (
    "You are an impartial, precise LLM evaluation judge. "
    "Respond ONLY with a valid JSON object matching the requested schema. "
    "Do not include markdown code fences or explanatory prose outside the JSON."
)


class TargetJudge(BaseJudge):
    """Use any BaseTarget (e.g., OllamaTarget, OpenAICompatibleTarget) as a Judge."""

    def __init__(
        self,
        target: BaseTarget,
        *,
        default_system_prompt: str = DEFAULT_JSON_SYSTEM_PROMPT,
        max_retries: int = 2,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name or f"judge:{target.name}", max_retries=max_retries)
        self.target = target
        self.default_system_prompt = default_system_prompt

    async def raw_generate(self, prompt: str, system_prompt: str | None = None) -> str:
        effective_system = system_prompt or self.default_system_prompt
        try:
            response = await self.target.generate(prompt, system_prompt=effective_system)
        except TargetError as exc:
            raise JudgeError(f"Judge backend '{self.name}' failed: {exc}") from exc

        if response.error:
            raise JudgeError(f"Judge backend '{self.name}' returned error: {response.error}")
        return response.output


class CallableJudge(BaseJudge):
    """Wrap a sync or async Python function (or mock judge) as a Judge."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        max_retries: int = 2,
        name: str | None = None,
    ) -> None:
        if not callable(fn):
            raise TypeError("CallableJudge requires a callable object.")
        inferred_name = name or getattr(fn, "__name__", None) or "callable-judge"
        super().__init__(name=inferred_name, max_retries=max_retries)
        self.fn = fn
        self._has_var_kw, self._accepted_kw = _accepts_var_kwargs(fn)

    async def raw_generate(self, prompt: str, system_prompt: str | None = None) -> str:
        kwargs: dict[str, Any] = {}
        if system_prompt is not None and (self._has_var_kw or "system_prompt" in self._accepted_kw):
            kwargs["system_prompt"] = system_prompt

        try:
            result = self.fn(prompt, **kwargs)
            if inspect.isawaitable(result):
                result = await result
        except JudgeError:
            raise
        except Exception as exc:
            raise JudgeError(f"CallableJudge '{self.name}' raised {type(exc).__name__}: {exc}") from exc

        if isinstance(result, dict):
            return json.dumps(result)
        if isinstance(result, str):
            return result
        raise JudgeError(
            f"CallableJudge '{self.name}' expected str or dict, got {type(result).__name__}."
        )
