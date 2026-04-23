"""Convert raw HotpotQA JSON into the lab QAExample format."""

from __future__ import annotations
import json
import pathlib
import random
import sys

RAW_PATH = pathlib.Path("data/hotpot_dev_distractor_v1.json")
OUT_PATH = pathlib.Path("data/hotpot_100.json")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100


def main() -> None:
    raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    random.seed(42)
    sample = random.sample(raw, min(N, len(raw)))

    converted = []
    for item in sample:
        context = [
            {"title": title, "text": " ".join(sents)} for title, sents in item["context"]
        ]
        converted.append(
            {
                "qid": item["_id"],
                "difficulty": item["level"],
                "question": item["question"],
                "gold_answer": item["answer"],
                "context": context,
            }
        )

    OUT_PATH.write_text(
        json.dumps(converted, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(converted)} examples to {OUT_PATH}")


if __name__ == "__main__":
    main()
