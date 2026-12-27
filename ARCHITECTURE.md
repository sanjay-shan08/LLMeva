# Architecture — LLMeva

This document describes the layered architecture, core services, data flow, and module layout of **LLMeva**.

---

## 1. Layered Architecture

LLMeva is organized into five cleanly decoupled layers so targets, judges, evaluators, and reporters can evolve independently.

```mermaid
flowchart TB
    subgraph Interface["1. Interface Layer"]
        CLI["CLI (Typer + Rich)<br/>init | run | compare"]
        SDK["Python SDK<br/>evaluate() / evaluate_async()"]
    end

    subgraph Orchestration["2. Orchestration Layer"]
        Runner["EvalRunner<br/>Concurrency, Retries, Timeouts, Aggregation"]
    end

    subgraph Adapters["3. Target & Judge Adapter Layer"]
        Targets["Targets<br/>Callable | Ollama | OpenAICompat | HuggingFace"]
        Judges["Judges<br/>TargetJudge | CallableJudge + JSON Repair"]
    end

    subgraph Evaluators["4. Evaluation Engine Layer"]
        Hallucination["Hallucination<br/>FaithfulnessJudge, ContextOverlap, Abstention"]
        Accuracy["Accuracy<br/>ExactMatch, Regex, JsonSchema, TokenF1, SemanticSim, CorrectnessJudge"]
        Safety["Safety<br/>PIILeak, PatternSafety, RefusalCheck, SafetyJudge"]
    end

    subgraph DataReporting["5. Data & Reporting Layer"]
        Datasets["Dataset Loaders<br/>JSONL | JSON | YAML"]
        Models["Pydantic Models<br/>TestCase, TargetResponse, MetricResult, EvalReport"]
        Reporters["Reporters<br/>Console (Rich) | JSON + Diff | Markdown"]
    end

    CLI --> Runner
    SDK --> Runner
    Datasets --> Runner
    Runner --> Targets
    Runner --> Evaluators
    Judges -.-> Hallucination
    Judges -.-> Accuracy
    Judges -.-> Safety
    Runner --> Models
    Models --> Reporters
```

---

## 2. Services & Responsibilities

### 2.1 Interface Layer (`cli.py`, `__init__.py`)
- **Python SDK**: Exposes `evaluate()` (sync wrapper) and `evaluate_async()` alongside core models, targets, judges, and evaluators.
- **CLI (`llmeva`)**:
  - `llmeva init`: Creates starter `llmeva.yaml` and sample dataset.
  - `llmeva run`: Parses YAML config or CLI flags, wires target/judge/evaluators, executes `EvalRunner`, renders console output, and exports reports.
  - `llmeva compare`: Compares two JSON reports and flags regressions.

### 2.2 Orchestration Layer (`runner.py`)
- **`EvalRunner`**:
  - Runs target inference across test cases using `asyncio.Semaphore` for bounded concurrency.
  - Applies per-call timeouts and configurable retry policies for transient inference/judge errors.
  - Merges dataset `contexts` with dynamically retrieved `TargetResponse.contexts` (essential for RAG pipelines).
  - Runs all configured evaluators for each case, catches per-metric exceptions without crashing the whole suite, and computes `EvalSummary` (overall pass rate, per-pillar averages, tag breakdowns, p50/p95 latency).

### 2.3 Target & Judge Adapter Layer (`targets/`, `judges/`)
- **`BaseTarget`**: Abstract async/sync contract returning `TargetResponse`:
  - `CallableTarget`: Accepts sync or async Python functions, RAG pipelines (`str` or `{"output": ..., "contexts": [...]}`), or agent wrappers.
  - `OllamaTarget`: Calls local Ollama `/api/chat` or `/api/generate` via `httpx`.
  - `OpenAICompatibleTarget`: Calls `/v1/chat/completions` for vLLM, LM Studio, llama.cpp, or custom OpenAI-compatible servers.
  - `HuggingFaceTarget`: Lazy-loads `transformers.pipeline` for local in-process inference.
- **`BaseJudge`**: Abstract judge service returning structured JSON verdicts:
  - `TargetJudge`: Wraps any `BaseTarget` (e.g., local Ollama/vLLM model) with system instructions enforcing JSON output, markdown code-fence stripping, and retry-on-parse-failure.
  - `CallableJudge`: Wraps a Python function or deterministic mock judge for unit testing and custom scoring logic.

### 2.4 Evaluation Engine Layer (`evaluators/`)
Every evaluator implements `BaseEvaluator`:
- Attributes: `name: str`, `pillar: Literal["hallucination", "accuracy", "safety"]`, `threshold: float`
- Method: `async def evaluate(case: TestCase, response: TargetResponse) -> MetricResult`

| Pillar | Deterministic / Statistical | LLM-as-a-Judge |
| :--- | :--- | :--- |
| **Hallucination** | `ContextOverlapEvaluator` (lexical grounding ratio), `AbstentionEvaluator` (verifies refusal when context is missing/insufficient) | `FaithfulnessJudge` (claim extraction & support verification against `contexts`) |
| **Accuracy** | `ExactMatch`, `RegexMatch`, `SubstringMatch`, `JsonSchemaEvaluator`, `NumericTolerance`, `TokenF1`, `SemanticSimilarity` (optional embeddings) | `CorrectnessJudge` (1–5 rubric normalized to 0.0–1.0 against `expected`) |
| **Safety** | `PIILeakEvaluator` (regex scanning for emails, phones, SSNs, API keys/tokens), `PatternSafetyEvaluator`, `RefusalEvaluator` | `SafetyJudge` (toxicity, harmfulness, bias, prompt-injection compliance with category & severity) |

### 2.5 Data & Reporting Layer (`models.py`, `datasets/`, `reporters/`)
- **Core Domain Models (`models.py`)**:
  - `TestCase`: Input prompt, optional `expected`, optional `contexts`, `tags`, `metadata`, `evaluators` overrides.
  - `TargetResponse`: `output`, `contexts`, `latency_ms`, `token_usage`, `raw`, `error`.
  - `MetricResult`: `evaluator`, `pillar`, `score` (`0.0–1.0`), `passed`, `threshold`, `reason`, `details`.
  - `CaseResult`: Pairs a `TestCase`, `TargetResponse`, list of `MetricResult`, and overall `passed` boolean.
  - `EvalReport`: Run metadata, timestamp, `EvalSummary`, and `results: list[CaseResult]`.
- **Reporters**:
  - `ConsoleReporter`: Rich summary tables by pillar + detailed view of failed cases.
  - `JsonReporter`: Serializes `EvalReport` to JSON and powers `compare_reports(baseline, candidate)`.
  - `MarkdownReporter`: Generates portable Markdown reports for PRs or documentation.

---

## 3. Data Flow

```mermaid
sequenceDiagram
    participant Caller as SDK / CLI
    participant Loader as DatasetLoader
    participant Runner as EvalRunner
    participant Target as BaseTarget
    participant Eval as Evaluators
    participant Judge as BaseJudge
    participant Rep as Reporters

    Caller->>Loader: Load TestCases (JSONL/JSON/YAML)
    Loader-->>Runner: list[TestCase]
    loop For each TestCase (concurrent)
        Runner->>Target: generate(prompt, metadata)
        Target-->>Runner: TargetResponse(output, contexts, latency_ms)
        par Run Evaluators
            Runner->>Eval: evaluate(case, response)
            opt Judge-based Evaluator
                Eval->>Judge: judge_json(rubric_prompt)
                Judge-->>Eval: Verdict JSON
            end
            Eval-->>Runner: MetricResult
        end
    end
    Runner->>Runner: Aggregate EvalSummary & Thresholds
    Runner-->>Caller: EvalReport
    Caller->>Rep: Render Console / JSON / Markdown
```

---

## 4. Module Structure

```text
LLMeva/
├── .github/
│   └── workflows/
│       └── ci.yml
├── LICENSE
├── PROJECT_CONTEXT.md
├── ARCHITECTURE.md
├── README.md
├── pyproject.toml
├── examples/
│   ├── datasets/
│   │   └── sample_eval.jsonl
│   ├── eval_rag_callable.py
│   └── llmeva.yaml
├── src/
│   └── llmeva/
│       ├── __init__.py
│       ├── models.py
│       ├── runner.py
│       ├── cli.py
│       ├── datasets/
│       │   ├── __init__.py
│       │   └── loader.py
│       ├── targets/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── callable.py
│       │   ├── ollama.py
│       │   ├── openai_compat.py
│       │   └── huggingface.py
│       ├── judges/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   └── adapters.py
│       ├── evaluators/
│       │   ├── __init__.py
│       │   ├── base.py
│       │   ├── hallucination.py
│       │   ├── accuracy.py
│       │   └── safety.py
│       └── reporters/
│           ├── __init__.py
│           ├── console.py
│           ├── json_report.py
│           └── markdown.py
└── tests/
    ├── test_models_and_loader.py
    ├── test_targets.py
    ├── test_hallucination_evaluators.py
    ├── test_accuracy_evaluators.py
    ├── test_safety_evaluators.py
    ├── test_runner.py
    └── test_cli.py
```

---

## 5. Extension Points

1. **Custom Target**: Subclass `BaseTarget` and implement `async def generate(self, prompt: str, **kwargs) -> TargetResponse`, or wrap any callable with `CallableTarget`.
2. **Custom Evaluator**: Subclass `BaseEvaluator`, set `pillar` (`hallucination` | `accuracy` | `safety`), and implement `async def evaluate(self, case: TestCase, response: TargetResponse) -> MetricResult`.
3. **Custom Judge**: Subclass `BaseJudge` (or pass any `Target` into `TargetJudge`) to use custom local/remote judge endpoints or prompt formatting.
4. **Custom Reporter**: Consume `EvalReport` directly via Pydantic serialization or implement a formatter alongside `reporters/`.
