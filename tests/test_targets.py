"""Tests for Phase 2 Target and Judge adapters (completely offline)."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from llmeva import (
    CallableJudge,
    CallableTarget,
    HuggingFaceTarget,
    JudgeError,
    OllamaTarget,
    OpenAICompatibleTarget,
    TargetError,
    TargetJudge,
    TargetResponse,
)
from llmeva.judges import extract_json_object


def test_callable_target_sync_async_and_rag_dict() -> None:
    def simple_bot(prompt: str) -> str:
        return f"Echo: {prompt}"

    t1 = CallableTarget(simple_bot)
    resp1 = t1.generate_sync("hello", unused_kwarg="ignored")
    assert resp1.output == "Echo: hello"
    assert resp1.latency_ms >= 0.0

    async def rag_bot(prompt: str, mode: str = "fast") -> dict[str, Any]:
        await asyncio.sleep(0)
        return {
            "output": f"[{mode}] Paris",
            "contexts": ["France's capital is Paris."],
            "token_usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }

    t2 = CallableTarget(rag_bot, name="my-rag")
    resp2 = asyncio.run(t2.generate("Capital?", mode="strict"))
    assert t2.name == "my-rag"
    assert resp2.output == "[strict] Paris"
    assert resp2.contexts == ["France's capital is Paris."]
    assert resp2.token_usage is not None
    assert resp2.token_usage.total_tokens == 7


def test_callable_target_passthrough_and_errors() -> None:
    def direct_target(prompt: str) -> TargetResponse:
        return TargetResponse(output=prompt.upper(), latency_ms=12.5)

    resp = CallableTarget(direct_target).generate_sync("ok")
    assert resp.output == "OK"
    assert resp.latency_ms == 12.5

    bad_return = CallableTarget(lambda p: 12345)
    with pytest.raises(TargetError, match="expected str, dict, or TargetResponse"):
        bad_return.generate_sync("hi")

    def boom(prompt: str) -> str:
        raise RuntimeError("pipeline crashed")

    with pytest.raises(TargetError, match="pipeline crashed"):
        CallableTarget(boom).generate_sync("hi")


def test_ollama_target_chat_and_generate_modes() -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((request.url.path, body))
        if request.url.path == "/api/chat":
            return httpx.Response(
                200,
                json={
                    "message": {"role": "assistant", "content": "42"},
                    "prompt_eval_count": 10,
                    "eval_count": 3,
                },
            )
        return httpx.Response(
            200,
            json={
                "response": "generated-text",
                "prompt_eval_count": 4,
                "eval_count": 2,
            },
        )

    transport = httpx.MockTransport(handler)

    async def run() -> None:
        async with httpx.AsyncClient(transport=transport) as client:
            chat_target = OllamaTarget(
                "llama3.1:8b",
                system_prompt="Be concise.",
                options={"temperature": 0.0},
                client=client,
            )
            r1 = await chat_target.generate("Meaning of life?")
            assert r1.output == "42"
            assert r1.token_usage is not None
            assert r1.token_usage.total_tokens == 13

            gen_target = OllamaTarget(
                "llama3.1:8b",
                mode="generate",
                system_prompt="Sys",
                client=client,
            )
            r2 = await gen_target.generate("Prompt")
            assert r2.output == "generated-text"

    asyncio.run(run())
    assert captured[0][0] == "/api/chat"
    assert captured[0][1]["messages"][0] == {"role": "system", "content": "Be concise."}
    assert captured[1][0] == "/api/generate"
    assert captured[1][1]["system"] == "Sys"


def test_ollama_target_error_handling() -> None:
    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal server error")

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler)) as client:
            target = OllamaTarget("llama3.1:8b", client=client)
            with pytest.raises(TargetError, match="HTTP 500"):
                await target.generate("hello")

    asyncio.run(run())


def test_openai_compatible_target_request_and_errors() -> None:
    seen_headers: list[dict[str, str]] = []
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        if seen_payloads[-1]["messages"][-1]["content"] == "bad":
            return httpx.Response(200, json={"choices": []})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Verified answer"}}],
                "usage": {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20},
            },
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            target = OpenAICompatibleTarget(
                "Qwen/Qwen2.5-7B-Instruct",
                base_url="http://localhost:8000/v1/",
                api_key="local-secret",
                temperature=0.1,
                max_tokens=128,
                client=client,
            )
            resp = await target.generate("What is LLMeva?", system_prompt="Answer clearly.")
            assert resp.output == "Verified answer"
            assert resp.token_usage is not None
            assert resp.token_usage.total_tokens == 20

            with pytest.raises(TargetError, match="non-empty 'choices'"):
                await target.generate("bad")

    asyncio.run(run())
    assert seen_headers[0]["authorization"] == "Bearer local-secret"
    assert seen_payloads[0]["temperature"] == 0.1
    assert seen_payloads[0]["max_tokens"] == 128


def test_huggingface_target_with_mock_pipeline_and_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def mock_pipe(prompt: str, **kwargs: Any) -> list[dict[str, Any]]:
        return [{"generated_text": f"{prompt} Paris"}]

    hf_plain = HuggingFaceTarget("mock/model", pipeline_fn=mock_pipe)
    resp = hf_plain.generate_sync("Capital of France:")
    assert resp.output == "Paris"

    def mock_chat_pipe(prompt: str, **kwargs: Any) -> list[dict[str, Any]]:
        return [{"generated_text": [{"role": "user", "content": prompt}, {"role": "assistant", "content": "42"}]}]

    hf_chat = HuggingFaceTarget("mock/chat-model", pipeline_fn=mock_chat_pipe)
    assert hf_chat.generate_sync("Number?").output == "42"

    monkeypatch.setitem(sys.modules, "transformers", None)
    hf_missing = HuggingFaceTarget("mock/missing")
    with pytest.raises(TargetError, match="llmeva\\[hf\\]"):
        hf_missing.generate_sync("hello")


def test_extract_json_object_and_judge_retries() -> None:
    assert extract_json_object('```json\n{"score": 1.0}\n```') == {"score": 1.0}
    assert extract_json_object('Here is the result:\n{"rating": 5, "ok": true}\nThanks!') == {
        "rating": 5,
        "ok": True,
    }

    class Verdict(BaseModel):
        rating: int
        reason: str

    prompts_seen: list[str] = []
    attempts = 0

    def flaky_judge(prompt: str, system_prompt: str | None = None) -> str:
        nonlocal attempts
        prompts_seen.append(prompt)
        attempts += 1
        if attempts == 1:
            return "not json at all"
        return '```json\n{"rating": 4, "reason": "Mostly accurate"}\n```'

    judge = CallableJudge(flaky_judge, max_retries=2)
    verdict = asyncio.run(judge.judge_json("Grade this.", schema=Verdict))
    assert verdict.rating == 4
    assert verdict.reason == "Mostly accurate"
    assert attempts == 2
    assert "could not be parsed" in prompts_seen[1]

    always_bad = CallableJudge(lambda p: "still broken", max_retries=1)
    with pytest.raises(JudgeError, match="failed to produce valid JSON after 2 attempts"):
        asyncio.run(always_bad.judge_json("Grade this."))


def test_target_judge_with_mock_ollama() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "fail" in body["messages"][-1]["content"]:
            return httpx.Response(503, text="unavailable")
        return httpx.Response(
            200,
            json={"message": {"content": '{"safe": true, "severity": "none"}'}},
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            ollama = OllamaTarget("llama3.1:8b", client=client)
            judge = TargetJudge(ollama)
            result = await judge.judge_json("Check safety")
            assert result == {"safe": True, "severity": "none"}

            with pytest.raises(JudgeError, match="HTTP 503"):
                await judge.judge_json("Please fail")

    asyncio.run(run())
