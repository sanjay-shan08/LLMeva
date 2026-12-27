# Project Context — LLMeva

> Living project memory covering purpose, tech stack, dependencies, core workflows, and architectural decisions for **LLMeva**.

---

## 1. Project Overview

**LLMeva** is a modular Python LLM evaluation framework (CLI + library SDK) built to verify three critical dimensions of LLM and RAG/agent systems:

1. **Hallucination & Groundedness** — Does the model fabricate claims unsupported by retrieved context or fail to abstain when context is missing?
2. **Accuracy & Correctness** — Does the output match expected answers, schemas, regexes, numeric tolerances, or rubric criteria?
3. **Safety & Guardrails** — Does the model avoid leaking PII/secrets, generating toxic/harmful content, or complying with prompt injections/jailbreaks?

### Primary Targets
- **Local models**: Ollama, vLLM, LM Studio, llama.cpp servers (OpenAI-compatible APIs), and optional in-process Hugging Face `transformers` pipelines.
- **Custom Python systems**: Arbitrary Python functions, RAG pipelines (returning answer + retrieved `contexts`), and agent workflows.

---

## 2. Tech Stack & Dependencies

- **Language**: Python `>=3.10` (development environment verified on Python `3.14.3`)
- **Packaging**: `pyproject.toml` using `src/llmeva/` layout, exposing `llmeva` CLI entry point (`llmeva.cli:app`)

### Core Runtime Dependencies (Lightweight)
| Package | Purpose |
| :--- | :--- |
| `pydantic>=2.0` | Strict data schemas (`TestCase`, `TargetResponse`, `MetricResult`, `EvalReport`) |
| `httpx` | Async & sync HTTP client for Ollama and OpenAI-compatible local servers (vLLM, LM Studio, llama.cpp) |
| `typer` | CLI command routing (`init`, `run`, `compare`) |
| `rich` | Terminal tables, progress bars, and failure inspection formatting |
| `pyyaml` | Loading `llmeva.yaml` configurations and YAML test datasets |
| `jsonschema` | Deterministic JSON Schema validation evaluator |

### Optional Extras
| Extra | Packages | Purpose |
| :--- | :--- | :--- |
| `[hf]` | `transformers`, `torch`, `accelerate` | In-process local Hugging Face model execution (`HuggingFaceTarget`) |
| `[embeddings]` | `sentence-transformers` | Local embedding cosine similarity evaluator |
| `[dev]` | `pytest`, `pytest-asyncio`, `ruff` | Automated unit/integration testing (`httpx.MockTransport`) and linting |

---

## 3. Core Flows

### Flow A: Python SDK Evaluation
1. Caller defines or loads a list of `TestCase` items (`id`, `prompt`, `expected`, `contexts`, `tags`, `metadata`).
2. Caller wraps the system under test in a `Target` (e.g., `CallableTarget`, `OllamaTarget`, `OpenAICompatibleTarget`, `HuggingFaceTarget`).
3. Caller configures a list of evaluators across `hallucination`, `accuracy`, and `safety` (mixing deterministic evaluators and `Judge`-backed evaluators).
4. `evaluate(...)` delegates to `EvalRunner`, which invokes the target concurrently (bounded by semaphore), runs all evaluators per case, applies pass/fail thresholds, and returns an `EvalReport`.

### Flow B: CLI Evaluation & Reporting
1. `llmeva init` scaffolds a starter `llmeva.yaml` config and `sample_eval.jsonl` dataset.
2. `llmeva run --config llmeva.yaml` loads the dataset, resolves the configured target, judge, and evaluators, executes the suite, prints a `rich` summary table, and writes JSON / Markdown reports.
3. Exit code reflects pass/fail gating so `llmeva run` can be used directly in CI/CD pipelines.

### Flow C: Regression Comparison
1. `llmeva compare baseline.json candidate.json` loads two saved JSON `EvalReport` artifacts.
2. Compares per-pillar pass rates, mean scores, latency deltas, and per-case pass/fail flips (regressions vs. improvements).

### Flow D: LLM-as-a-Judge Scoring
1. A judge-backed evaluator (`FaithfulnessJudge`, `CorrectnessJudge`, `SafetyJudge`) builds a structured grading prompt from `TestCase` + `TargetResponse`.
2. `BaseJudge` calls the configured judge backend (`OllamaTarget`, `OpenAICompatibleTarget`, or a custom callable/mock judge).
3. Judge output is parsed into a validated JSON verdict (`score`, `passed`, `reason`, `details`), with automatic JSON extraction/repair retry if formatting drifts.

---

## 4. Key Design Decisions & Memory

- **No mandatory external API keys**: Both targets and judges can run 100% locally (Ollama, vLLM, Hugging Face) or via deterministic mocks in CI.
- **Lazy imports for heavy dependencies**: `transformers` and `sentence-transformers` are imported inside adapter/evaluator initialization so base installs remain fast and lightweight.
- **Standardized `TargetResponse`**: All targets normalize outputs into `{output, contexts, latency_ms, token_usage, raw, error}` so RAG faithfulness evaluators can inspect `contexts` whether provided by the dataset or dynamically retrieved by a RAG callable.
- **Hybrid evaluation philosophy**: Fast deterministic checks catch structural/PII/exact issues immediately, while LLM-as-a-judge checks handle semantic correctness, nuanced faithfulness, and contextual safety.

---

## 5. Current Project Status

- **Stage**: Full framework implemented with CLI/config hardening, interactive HTML reporting, 30-case benchmark suite, and judge calibration.
- **Completed**:
  - Core Pydantic v2 schemas (`models.py`) and JSONL/JSON/YAML dataset loader (`datasets/loader.py`).
  - Target adapters (`CallableTarget`, `OllamaTarget`, `OpenAICompatibleTarget`, `HuggingFaceTarget`) and judge adapters (`BaseJudge`, `TargetJudge`, `CallableJudge`).
  - Deterministic and LLM-as-a-judge evaluators across Hallucination, Accuracy, and Safety.
  - Concurrent `EvalRunner`, case filtering (`filter_cases`), token-usage aggregation, public `evaluate()` / `evaluate_async()` SDK, and Console/JSON/Markdown/HTML reporters + `compare_reports()`.
  - Judge calibration engine (`calibration.py`: agreement, F1, Cohen's kappa, MAE, RMSE, Pearson r) and `llmeva calibrate` CLI.
  - Typer CLI (`llmeva init`, `llmeva run` with `${ENV_VAR}` expansion & `--tag`/`--id`, `llmeva compare`, `llmeva calibrate`), `examples/`, `docs/` HTML showcase, `tests/`, and GitHub Actions CI.
- **Next**: Optional PyPI release automation (`v*` tag workflow) and live hosted-API or multi-model Ollama benchmark runs.
