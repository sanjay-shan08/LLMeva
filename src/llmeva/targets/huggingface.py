"""Optional local Hugging Face transformers pipeline target adapter."""

from __future__ import annotations

import asyncio
from typing import Any

from llmeva.models import TargetResponse
from llmeva.targets.base import BaseTarget, TargetError


class HuggingFaceTarget(BaseTarget):
    """Evaluate an in-process Hugging Face `transformers` pipeline lazily."""

    def __init__(
        self,
        model: str,
        *,
        task: str = "text-generation",
        system_prompt: str | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        pipeline_kwargs: dict[str, Any] | None = None,
        name: str | None = None,
        pipeline_fn: Any | None = None,
    ) -> None:
        super().__init__(name=name or f"hf:{model}")
        self.model = model
        self.task = task
        self.system_prompt = system_prompt
        self.generation_kwargs = dict(generation_kwargs) if generation_kwargs else {}
        self.pipeline_kwargs = dict(pipeline_kwargs) if pipeline_kwargs else {}
        self._pipeline_fn = pipeline_fn

    def _get_pipeline(self) -> Any:
        if self._pipeline_fn is not None:
            return self._pipeline_fn
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise TargetError(
                "HuggingFaceTarget requires the optional 'hf' dependencies. "
                "Install with: pip install 'llmeva[hf]'"
            ) from exc

        self._pipeline_fn = pipeline(self.task, model=self.model, **self.pipeline_kwargs)
        return self._pipeline_fn

    def _invoke_sync(self, prompt: str, **kwargs: Any) -> TargetResponse:
        pipe = self._get_pipeline()
        system_prompt = kwargs.get("system_prompt", self.system_prompt)
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        gen_kwargs = {**self.generation_kwargs, **kwargs.get("generation_kwargs", {})}

        outputs = pipe(full_prompt, **gen_kwargs)
        if not isinstance(outputs, list) or not outputs:
            raise TargetError("HuggingFaceTarget pipeline returned an empty result.")

        first = outputs[0]
        if isinstance(first, dict) and "generated_text" in first:
            generated = first["generated_text"]
        elif isinstance(first, dict) and "summary_text" in first:
            generated = first["summary_text"]
        else:
            generated = str(first)

        if isinstance(generated, list) and generated and isinstance(generated[-1], dict):
            text = str(generated[-1].get("content", ""))
        else:
            text = str(generated)
            if text.startswith(full_prompt):
                text = text[len(full_prompt) :].lstrip()

        return TargetResponse(output=text, raw=outputs)

    async def _generate(self, prompt: str, **kwargs: Any) -> TargetResponse:
        try:
            return await asyncio.to_thread(self._invoke_sync, prompt, **kwargs)
        except TargetError:
            raise
        except Exception as exc:
            raise TargetError(f"HuggingFaceTarget '{self.model}' failed: {exc}") from exc
