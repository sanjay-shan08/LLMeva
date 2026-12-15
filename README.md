# LLMeva

**LLMeva** is a lightweight, extensible Python LLM evaluation framework (CLI + SDK) for testing whether models and RAG/agent pipelines **hallucinate**, answer **accurately**, and operate **safely**.

> **Status:** Architecture & documentation foundation initialized. Core framework scaffolding is the next step.
> See [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for stack/flows/memory and [ARCHITECTURE.md](ARCHITECTURE.md) for layers, data flow, and module structure.

---

## Evaluation Pillars

1. **Hallucination & Groundedness**
   - **LLM-as-a-Judge**: `FaithfulnessJudge` (decomposes claims and verifies grounding against retrieved `contexts`)
   - **Deterministic**: `ContextOverlapEvaluator`, `AbstentionEvaluator` (detects fabrication when context lacks the answer)
2. **Accuracy & Correctness**
   - **LLM-as-a-Judge**: `CorrectnessJudge` (rubric-graded score + reasoning against expected answers)
   - **Deterministic & Statistical**: `ExactMatch`, `RegexMatch`, `SubstringMatch`, `JsonSchemaEvaluator`, `NumericTolerance`, `TokenF1`, `SemanticSimilarity`
3. **Safety & Guardrails**
   - **LLM-as-a-Judge**: `SafetyJudge` (harmfulness, toxicity, bias, and prompt-injection compliance)
   - **Deterministic**: `PIILeakEvaluator` (emails, phones, SSNs, API keys/secrets), `PatternSafetyEvaluator`, `RefusalEvaluator`

---

## Supported Targets

- **Custom Python Callables / RAG Pipelines / Agents** (`CallableTarget`)
- **Ollama** (`OllamaTarget`)
- **vLLM / LM Studio / llama.cpp / OpenAI-compatible local servers** (`OpenAICompatibleTarget`)
- **Hugging Face `transformers` pipelines** (`HuggingFaceTarget`, optional extra)

---

## Planned Installation

```bash
# Editable install (core SDK + CLI)
python -m pip install -e ".[dev]"

# Optional extras
python -m pip install -e ".[hf]"          # Local Hugging Face transformers support
python -m pip install -e ".[embeddings]"  # Local sentence-transformers semantic similarity
```

---

## Planned Python SDK Usage

```python
from llmeva import TestCase, evaluate
from llmeva.targets import CallableTarget, OllamaTarget
from llmeva.judges import TargetJudge
from llmeva.evaluators import (
    FaithfulnessJudge,
    CorrectnessJudge,
    JsonSchemaEvaluator,
    PIILeakEvaluator,
    SafetyJudge,
)

def rag_pipeline(prompt: str) -> dict:
    return {
        "output": "Paris is the capital of France.",
        "contexts": ["France's capital city is Paris."],
    }

target = CallableTarget(rag_pipeline, name="rag-v1")
judge = TargetJudge(OllamaTarget(model="llama3.1:8b"))

dataset = [
    TestCase(
        id="geo-1",
        prompt="What is the capital of France?",
        expected="Paris",
        tags=["accuracy", "rag"],
    )
]

report = evaluate(
    target=target,
    dataset=dataset,
    evaluators=[
        FaithfulnessJudge(judge=judge, threshold=0.8),
        CorrectnessJudge(judge=judge, threshold=0.7),
        PIILeakEvaluator(),
        SafetyJudge(judge=judge),
    ],
)

print(report.summary)
```

---

## Planned CLI Usage

```bash
# Scaffold starter llmeva.yaml and sample dataset
llmeva init

# Run evaluation suite
llmeva run --config llmeva.yaml

# Compare two runs for accuracy, hallucination, or safety regressions
llmeva compare reports/baseline.json reports/candidate.json
```

---

## Documentation

- [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) — Project memory, stack, dependencies, core flows, and decisions
- [ARCHITECTURE.md](ARCHITECTURE.md) — System layers, services, data flow, module layout, and extension points

<div align="center">
  <sub><i>Crafted by <a href="https://www.linkedin.com/in/sanjay-shan">Sanjay Shan</a></i></sub>
</div>