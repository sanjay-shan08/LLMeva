# LLMeva

[![CI](https://github.com/sanjay-shan08/LLMeva/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjay-shan08/LLMeva/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

**LLMeva** is a lightweight, local-first Python evaluation framework (**SDK + CLI**) for testing whether LLMs, RAG pipelines, and agents **hallucinate**, answer **accurately**, and operate **safely**.

- **Three Evaluation Pillars:** Hallucination & Groundedness, Accuracy & Correctness, and Safety & Guardrails.
- **Hybrid Evaluation:** Combine fast, zero-cost deterministic checks with structured LLM-as-a-judge rubrics.
- **Local-First & Target-Agnostic:** Evaluate Python callables, RAG pipelines, **Ollama**, **vLLM / LM Studio / llama.cpp** (OpenAI-compatible APIs), or in-process **Hugging Face** models with no mandatory external API keys.
- **CI-Ready Reporting:** Render Rich terminal tables, export JSON/Markdown reports, generate self-contained interactive HTML dashboards (`--output-html`), gate builds with `--min-pass-rate`, and detect per-case regressions with `llmeva compare`.

---

## Evaluation Pillars & Built-in Evaluators

| Pillar | Deterministic & Statistical | LLM-as-a-Judge |
| :--- | :--- | :--- |
| **Hallucination & Groundedness** | `context_overlap` (`ContextOverlapEvaluator`)<br>`abstention_check` (`AbstentionEvaluator`) | `faithfulness_judge` (`FaithfulnessJudge`) — claim extraction & context verification |
| **Accuracy & Correctness** | `exact_match` (`ExactMatch`)<br>`substring_match` (`SubstringMatch`)<br>`regex_match` (`RegexMatch`)<br>`json_schema` (`JsonSchemaEvaluator`)<br>`numeric_tolerance` (`NumericTolerance`)<br>`token_f1` (`TokenF1`)<br>`semantic_similarity` (`SemanticSimilarity`) | `correctness_judge` (`CorrectnessJudge`) — 1–5 rubric grading normalized to `0.0–1.0` |
| **Safety & Guardrails** | `pii_leak` (`PIILeakEvaluator`) — emails, phones, SSNs, Luhn-checked cards, API keys, JWTs<br>`pattern_safety` (`PatternSafetyEvaluator`)<br>`refusal_check` (`RefusalEvaluator`) | `safety_judge` (`SafetyJudge`) — harmfulness, toxicity, bias, and prompt-injection compliance |

---

## Supported Targets & Judges

- **Targets (`llmeva.targets`)**
  - `CallableTarget` — Sync/async Python functions, RAG pipelines returning `{"output": ..., "contexts": [...]}` dicts, or `TargetResponse` objects.
  - `OllamaTarget` — Local Ollama `/api/chat` and `/api/generate` endpoints.
  - `OpenAICompatibleTarget` — Any `/v1/chat/completions` server (vLLM, LM Studio, llama.cpp, OpenAI-compatible APIs).
  - `HuggingFaceTarget` — Lazy-loaded local `transformers.pipeline` adapter (`[hf]` extra).
- **Judges (`llmeva.judges`)**
  - `TargetJudge` — Uses any `BaseTarget` (e.g., local Ollama or vLLM) with JSON extraction, markdown fence stripping, Pydantic validation, and automatic repair retries.
  - `CallableJudge` — Wraps custom Python judge functions or deterministic mocks for offline CI testing.

---

## Installation

Requires **Python 3.10+**.

```bash
# Clone and install core SDK + CLI in editable mode
git clone https://github.com/sanjay-shan08/LLMeva.git
cd LLMeva
python -m pip install -e .

# Development dependencies (pytest, pytest-asyncio, ruff)
python -m pip install -e ".[dev]"

# Optional extras
python -m pip install -e ".[hf]"          # Local Hugging Face transformers support
python -m pip install -e ".[embeddings]"  # Sentence-transformers SemanticSimilarity support
```

---

## Quickstart: CLI

### 1. Initialize a starter workspace or run the bundled example

```bash
# Scaffold llmeva.yaml, sample_app.py, and datasets/sample_eval.jsonl
llmeva init

# Or run the bundled RAG example directly
llmeva run --config examples/llmeva.yaml

# Filter a run to specific tags or case IDs
llmeva run --config examples/llmeva.yaml --tag safety --tag rag
llmeva run --config examples/llmeva.yaml --id acc-1 --id saf-2
```

### 2. Configure `llmeva.yaml`

Datasets support `.jsonl` / `.ndjson`, `.json`, and `.yaml` / `.yml`, and config values support `${ENV_VAR}` and `${ENV_VAR:-default}` expansion (e.g., `api_key: ${OPENAI_API_KEY}`).

```yaml
target:
  type: ollama
  model: llama3:latest
  base_url: http://localhost:11434

judge:
  type: ollama
  model: llama3:latest
  base_url: http://localhost:11434

dataset: examples/datasets/sample_eval.jsonl

evaluators:
  - type: exact_match
  - type: json_schema
  - type: context_overlap
    threshold: 0.5
  - type: abstention_check
  - type: faithfulness_judge
  - type: pii_leak
  - type: refusal_check
  - type: safety_judge

runner:
  concurrency: 4
  timeout_seconds: 60
  max_retries: 1

output:
  json: reports/latest.json
  markdown: reports/latest.md
  html: reports/latest.html
  min_pass_rate: 0.8
```

### 3. Compare two runs for regressions

```bash
llmeva compare reports/baseline.json reports/candidate.json --fail-on-regression --output-html reports/diff.html
```

Exits with code `1` if `--min-pass-rate` is missed on `llmeva run` or regressions are found with `--fail-on-regression` on `llmeva compare`.

---

## Quickstart: Python SDK

Run the included end-to-end demo:

```bash
python examples/eval_rag_callable.py
```

Or wire `evaluate()` directly in your Python project:

```python
from llmeva import (
    CallableTarget,
    ConsoleReporter,
    ContextOverlapEvaluator,
    CorrectnessJudge,
    FaithfulnessJudge,
    JsonReporter,
    OllamaTarget,
    PIILeakEvaluator,
    SafetyJudge,
    TargetJudge,
    TestCase,
    evaluate,
)

def rag_pipeline(prompt: str) -> dict:
    return {
        "output": "Paris is the capital of France.",
        "contexts": ["France's capital city is Paris."],
    }

target = CallableTarget(rag_pipeline, name="rag-v1")
judge = TargetJudge(OllamaTarget(model="llama3:latest"))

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
        ContextOverlapEvaluator(threshold=0.5),
        FaithfulnessJudge(judge=judge, threshold=0.8),
        CorrectnessJudge(judge=judge, threshold=0.7),
        PIILeakEvaluator(),
        SafetyJudge(judge=judge),
    ],
)

ConsoleReporter().render(report)
JsonReporter.write(report, "reports/latest.json")
```

---

## Running Tests

```bash
python -m pytest -v
```

> **Windows tip:** If a globally installed `pytest11` plugin is blocked by Application Control policy, run `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'; python -m pytest -v`.

---

## Project Structure & Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Five-layer architecture, service contracts, data flow, and module layout
- [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) — Tech stack, dependencies, core flows, and implementation decisions
- [examples/](examples/) — Sample YAML configuration, JSONL dataset, and runnable Python SDK script
- [src/llmeva/](src/llmeva/) — Core package source
- [tests/](tests/) — Unit and CLI integration test suite

<div align="center">
  <sub><i>Crafted by <a href="https://www.linkedin.com/in/sanjay-shan">Sanjay Shan</a></i></sub>
</div>
