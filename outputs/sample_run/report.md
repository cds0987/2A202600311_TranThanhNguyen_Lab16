# Lab 16 Benchmark Report

## Metadata
- Dataset: hotpot_mini.json
- Mode: mock
- Records: 16
- Agents: react, reflexion

## Summary
| Metric | ReAct | Reflexion | Delta |
|---|---:|---:|---:|
| EM | 0.5 | 1.0 | 0.5 |
| Avg attempts | 1 | 1.5 | 0.5 |
| Avg token estimate | 0 | 0 | 0 |
| Avg latency (ms) | 0 | 0 | 0 |

## Failure modes
```json
{
  "react": {
    "none": 4,
    "incomplete_multi_hop": 1,
    "wrong_final_answer": 1,
    "entity_drift": 2
  },
  "reflexion": {
    "none": 8
  },
  "overall": {
    "none": 12,
    "incomplete_multi_hop": 1,
    "wrong_final_answer": 1,
    "entity_drift": 2
  }
}
```

## Extensions implemented
- structured_evaluator
- reflection_memory
- benchmark_report_json
- mock_mode_for_autograding

## Discussion
This benchmark was executed in mock mode and compares single-attempt ReAct against multi-attempt Reflexion on the same QA set. ReAct achieved EM=0.5 with average attempts=1, tokens=0, and latency=0 ms. Reflexion achieved EM=1.0 with average attempts=1.5, tokens=0, and latency=0 ms. The deltas (Reflexion minus ReAct) are EM=0.5, attempts=0.5, tokens=0, latency=0 ms. From failure analysis, ReAct failures are distributed as {'none': 4, 'incomplete_multi_hop': 1, 'wrong_final_answer': 1, 'entity_drift': 2}, while Reflexion failures are {'none': 8}. These numbers suggest reflection memory can recover from incomplete multi-hop chains and entity drift, but gains are constrained by evaluator quality and by whether the actor actually follows the strategy note on later attempts. Practical tradeoff is straightforward: improved correctness can require more attempts and therefore higher token usage and latency. Remaining errors usually indicate either unresolved evidence grounding or over-correction after reflection.
