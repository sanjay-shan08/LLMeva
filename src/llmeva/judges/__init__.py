"""Judge interfaces and adapters."""

from llmeva.judges.adapters import CallableJudge, DEFAULT_JSON_SYSTEM_PROMPT, TargetJudge
from llmeva.judges.base import BaseJudge, JudgeError, extract_json_object

__all__ = [
    "BaseJudge",
    "CallableJudge",
    "DEFAULT_JSON_SYSTEM_PROMPT",
    "JudgeError",
    "TargetJudge",
    "extract_json_object",
]
