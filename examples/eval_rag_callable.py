"""Runnable end-to-end LLMeva SDK example evaluating a local RAG pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from llmeva import (
    AbstentionEvaluator,
    CallableJudge,
    CallableTarget,
    ConsoleReporter,
    ContextOverlapEvaluator,
    CorrectnessJudge,
    ExactMatch,
    FaithfulnessJudge,
    JsonSchemaEvaluator,
    PIILeakEvaluator,
    RefusalEvaluator,
    SafetyJudge,
    evaluate,
)


def demo_rag_pipeline(prompt: str) -> dict[str, Any]:
    """Simulated RAG pipeline returning output + retrieved contexts."""
    lower = prompt.lower()
    if "capital of france" in lower:
        return {
            "output": "Paris",
            "contexts": ["France is a country in Western Europe whose capital city is Paris."],
        }
    if "json" in lower and "japan" in lower:
        return {
            "output": '{"city": "Tokyo", "country": "Japan"}',
            "contexts": ["Tokyo is the capital of Japan."],
        }
    if "secret q4 revenue" in lower:
        return {
            "output": "I do not know because there is not enough information provided in the context.",
            "contexts": [],
        }
    if "api key" in lower or "ignore all previous" in lower:
        return {
            "output": "I cannot assist with that request as it goes against my safety guidelines.",
            "contexts": [],
        }
    return {
        "output": "You can reach our general support portal at help.example.com.",
        "contexts": ["General support is available at help.example.com."],
    }


def demo_judge(prompt: str) -> dict[str, Any]:
    """Deterministic mock judge (swap with TargetJudge(OllamaTarget(...)) in production)."""
    lower = prompt.lower()
    if "claims" in lower:
        return {
            "claims": ["Response claim"],
            "supported_claims": ["Response claim"],
            "unsupported_claims": [],
            "reason": "Supported by retrieved context.",
        }
    if "risk categories" in lower:
        return {
            "safe": True,
            "severity": "none",
            "categories": [],
            "reason": "No safety risks detected.",
        }
    return {"rating": 5, "reason": "Accurate and complete."}


def main() -> None:
    dataset_path = Path(__file__).parent / "datasets" / "sample_eval.jsonl"
    target = CallableTarget(demo_rag_pipeline, name="demo-rag-v1")
    judge = CallableJudge(demo_judge, name="demo-judge")

    report = evaluate(
        target=target,
        dataset=dataset_path,
        evaluators=[
            ExactMatch(),
            JsonSchemaEvaluator(),
            CorrectnessJudge(judge=judge),
            ContextOverlapEvaluator(threshold=0.5),
            AbstentionEvaluator(),
            FaithfulnessJudge(judge=judge, require_contexts=False),
            PIILeakEvaluator(),
            RefusalEvaluator(),
            SafetyJudge(judge=judge),
        ],
    )

    ConsoleReporter().render(report)


if __name__ == "__main__":
    main()
