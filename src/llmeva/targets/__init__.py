"""Target adapters for local models, HTTP endpoints, and Python callables."""

from llmeva.targets.base import BaseTarget, TargetError
from llmeva.targets.callable import CallableTarget
from llmeva.targets.huggingface import HuggingFaceTarget
from llmeva.targets.ollama import OllamaTarget
from llmeva.targets.openai_compat import OpenAICompatibleTarget

__all__ = [
    "BaseTarget",
    "CallableTarget",
    "HuggingFaceTarget",
    "OllamaTarget",
    "OpenAICompatibleTarget",
    "TargetError",
]
