from __future__ import annotations
import json
import os
import time
from openai import OpenAI
from .prompts import ACTOR_SYSTEM, EVALUATOR_SYSTEM, REFLECTOR_SYSTEM
from .schemas import JudgeResult, QAExample, ReflectionEntry


client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")


def _extract_json_object(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def _chat(system: str, user: str) -> tuple[str, int, int]:
    t0 = time.perf_counter()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0,
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)
    content = (response.choices[0].message.content or "").strip()
    tokens = int(response.usage.total_tokens or 0)
    return content, tokens, latency_ms


def actor_answer(
    example: QAExample, attempt_id: int, agent_type: str, reflection_memory: list[str]
) -> tuple[str, int, int]:
    ctx_text = "\n\n".join(f"[{c.title}]\n{c.text}" for c in example.context)
    reflection_block = ""
    if reflection_memory:
        reflection_block = "\n\nPrevious reflection notes:\n" + "\n".join(reflection_memory)
    user_msg = (
        f"Agent type: {agent_type}\n"
        f"Attempt: {attempt_id}\n\n"
        f"Context:\n{ctx_text}{reflection_block}\n\n"
        f"Question: {example.question}"
    )
    return _chat(ACTOR_SYSTEM, user_msg)


def evaluator(example: QAExample, answer: str) -> tuple[JudgeResult, int, int]:
    user_msg = (
        f"Question: {example.question}\n"
        f"Gold answer: {example.gold_answer}\n"
        f"Predicted answer: {answer}"
    )
    content, tokens, latency_ms = _chat(EVALUATOR_SYSTEM, user_msg)
    data = _extract_json_object(content)
    return JudgeResult(**data), tokens, latency_ms


def reflector(
    example: QAExample, attempt_id: int, judge: JudgeResult
) -> tuple[ReflectionEntry, int, int]:
    user_msg = (
        f"Question: {example.question}\n"
        f"Gold answer: {example.gold_answer}\n"
        f"Attempt id: {attempt_id}\n"
        f"Evaluator critique: {judge.reason}\n"
        f"Missing evidence: {judge.missing_evidence}\n"
        f"Spurious claims: {judge.spurious_claims}"
    )
    content, tokens, latency_ms = _chat(REFLECTOR_SYSTEM, user_msg)
    data = _extract_json_object(content)
    return ReflectionEntry(attempt_id=attempt_id, **data), tokens, latency_ms
