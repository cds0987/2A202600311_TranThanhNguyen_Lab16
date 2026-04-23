from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Literal
from .schemas import AttemptTrace, QAExample, ReflectionEntry, RunRecord

if os.environ.get("USE_MOCK", "1") == "1":
    from .mock_runtime import FAILURE_MODE_BY_QID, actor_answer, evaluator, reflector

    def _wrap_actor(example, attempt_id, agent_type, reflection_memory):
        return actor_answer(example, attempt_id, agent_type, reflection_memory), 0, 0

    def _wrap_evaluator(example, answer):
        return evaluator(example, answer), 0, 0

    def _wrap_reflector(example, attempt_id, judge):
        return reflector(example, attempt_id, judge), 0, 0
else:
    from .llm_runtime import actor_answer as _wrap_actor
    from .llm_runtime import evaluator as _wrap_evaluator
    from .llm_runtime import reflector as _wrap_reflector

    FAILURE_MODE_BY_QID = {}


@dataclass
class BaseAgent:
    agent_type: Literal["react", "reflexion"]
    max_attempts: int = 1

    def run(self, example: QAExample) -> RunRecord:
        reflection_memory: list[str] = []
        reflections: list[ReflectionEntry] = []
        traces: list[AttemptTrace] = []
        final_answer = ""
        final_score = 0

        for attempt_id in range(1, self.max_attempts + 1):
            answer, act_tok, act_lat = _wrap_actor(
                example, attempt_id, self.agent_type, reflection_memory
            )
            judge, eval_tok, eval_lat = _wrap_evaluator(example, answer)
            token_estimate = act_tok + eval_tok
            latency_ms = act_lat + eval_lat

            trace = AttemptTrace(
                attempt_id=attempt_id,
                answer=answer,
                score=judge.score,
                reason=judge.reason,
                token_estimate=token_estimate,
                latency_ms=latency_ms,
            )
            final_answer = answer
            final_score = judge.score
            traces.append(trace)

            if judge.score == 1:
                break

            if self.agent_type == "reflexion" and attempt_id < self.max_attempts:
                entry, ref_tok, ref_lat = _wrap_reflector(example, attempt_id, judge)
                reflections.append(entry)
                reflection_memory.append(
                    f"[Attempt {attempt_id}] Lesson: {entry.lesson} | Strategy: {entry.next_strategy}"
                )
                trace.token_estimate += ref_tok
                trace.latency_ms += ref_lat

        total_tokens = sum(t.token_estimate for t in traces)
        total_latency = sum(t.latency_ms for t in traces)
        failure_mode = (
            "none"
            if final_score == 1
            else FAILURE_MODE_BY_QID.get(example.qid, "wrong_final_answer")
        )

        return RunRecord(
            qid=example.qid,
            question=example.question,
            gold_answer=example.gold_answer,
            agent_type=self.agent_type,
            predicted_answer=final_answer,
            is_correct=bool(final_score),
            attempts=len(traces),
            token_estimate=total_tokens,
            latency_ms=total_latency,
            failure_mode=failure_mode,
            reflections=reflections,
            traces=traces,
        )


class ReActAgent(BaseAgent):
    def __init__(self) -> None:
        super().__init__(agent_type="react", max_attempts=1)


class ReflexionAgent(BaseAgent):
    def __init__(self, max_attempts: int = 3) -> None:
        super().__init__(agent_type="reflexion", max_attempts=max_attempts)
