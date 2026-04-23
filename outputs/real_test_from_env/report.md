# Lab 16 Benchmark Report

## Metadata
- Dataset: hotpot_mini.json
- Mode: real
- Records: 16
- Agents: react, reflexion

## Summary
| Metric | ReAct | Reflexion | Delta |
|---|---:|---:|---:|
| EM | 1.0 | 1.0 | 0.0 |
| Avg attempts | 1 | 1 | 0 |
| Avg token estimate | 361.62 | 361.25 | -0.37 |
| Avg latency (ms) | 2657.25 | 2333.5 | -323.75 |

## Failure modes
```json
{
  "react": {
    "none": 8
  },
  "reflexion": {
    "none": 8
  },
  "overall": {
    "none": 16
  }
}
```

## Extensions implemented
- structured_evaluator
- reflection_memory
- benchmark_report_json

## Discussion
This benchmark was executed in real mode and compares single-attempt ReAct against multi-attempt Reflexion on the same QA set. ReAct achieved EM=1.0 with average attempts=1, tokens=361.62, and latency=2657.25 ms. Reflexion achieved EM=1.0 with average attempts=1, tokens=361.25, and latency=2333.5 ms. The deltas (Reflexion minus ReAct) are EM=0.0, attempts=0, tokens=-0.37, latency=-323.75 ms. From failure analysis, ReAct failures are distributed as {'none': 8}, while Reflexion failures are {'none': 8}. These numbers suggest reflection memory can recover from incomplete multi-hop chains and entity drift, but gains are constrained by evaluator quality and by whether the actor actually follows the strategy note on later attempts. Practical tradeoff is straightforward: improved correctness can require more attempts and therefore higher token usage and latency. Remaining errors usually indicate either unresolved evidence grounding or over-correction after reflection.
