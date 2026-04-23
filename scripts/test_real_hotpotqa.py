"""Run stratified real HotpotQA benchmark and generate charts + difficulty reports."""

from __future__ import annotations
import argparse
import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

# Ensure matplotlib cache is writable in restricted environments.
os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache") / "matplotlib"))

import matplotlib.pyplot as plt
import pandas as pd
from datasets import load_dataset
from dotenv import load_dotenv
from tqdm import tqdm


DIFFICULTIES = ("easy", "medium", "hard")


def _normalize_context(raw_context: object) -> list[dict[str, str]]:
    chunks: list[dict[str, str]] = []

    if isinstance(raw_context, dict):
        titles = list(raw_context.get("title", []))
        sentence_groups = raw_context.get("sentences", [])
        if isinstance(sentence_groups, list):
            for i, title in enumerate(titles):
                sents = sentence_groups[i] if i < len(sentence_groups) else []
                if not isinstance(sents, list):
                    sents = []
                chunks.append({"title": str(title), "text": " ".join(str(s) for s in sents)})
        return chunks

    if isinstance(raw_context, list):
        for item in raw_context:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            title = str(item[0])
            sents = item[1] if isinstance(item[1], list) else []
            chunks.append({"title": title, "text": " ".join(str(s) for s in sents)})
        return chunks

    return chunks


def _convert_row(row: dict) -> dict:
    level = str(row.get("level", "medium")).lower()
    if level not in set(DIFFICULTIES):
        level = "medium"
    return {
        "qid": str(row.get("id", "")),
        "difficulty": level,
        "question": str(row.get("question", "")),
        "gold_answer": str(row.get("answer", "")),
        "context": _normalize_context(row.get("context")),
    }


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _sample_by_difficulty(ds, quotas: dict[str, int], seed: int):
    rng = random.Random(seed)
    index_by_diff: dict[str, list[int]] = {}

    for idx, row in enumerate(ds):
        level = str(row.get("level", "")).lower().strip()
        if level:
            index_by_diff.setdefault(level, []).append(idx)

    available = sorted(index_by_diff.keys())
    print(f"[info] Actual difficulty levels in dataset: {available}")
    for lvl, idxs in index_by_diff.items():
        print(f"  '{lvl}': {len(idxs)} samples")

    # Map requested difficulties to whatever is actually available
    FALLBACK: dict[str, list[str]] = {
        "easy":   ["easy", "medium", "hard"],
        "medium": ["medium", "hard", "easy"],
        "hard":   ["hard", "medium", "easy"],
    }

    selected: list[int] = []
    for diff in DIFFICULTIES:
        needed = quotas.get(diff, 0)
        if needed == 0:
            continue
        pool: list[int] = []
        used_level = diff
        for candidate in FALLBACK.get(diff, [diff]):
            if candidate in index_by_diff and len(index_by_diff[candidate]) >= needed:
                pool = index_by_diff[candidate]
                used_level = candidate
                break
        if len(pool) < needed:
            raise RuntimeError(
                f"Not enough '{diff}' samples: need {needed}, "
                f"got {len(index_by_diff.get(diff, []))}. "
                f"Available levels: {available}"
            )
        if used_level != diff:
            print(f"[warn] No '{diff}' level found — using '{used_level}' as fallback")
        selected.extend(rng.sample(pool, needed))

    rng.shuffle(selected)
    return ds.select(selected)


def _build_run_dataframe(out_dir: Path, dataset_rows: list[dict]) -> pd.DataFrame:
    react_rows = _read_jsonl(out_dir / "react_runs.jsonl")
    reflex_rows = _read_jsonl(out_dir / "reflexion_runs.jsonl")
    all_rows = react_rows + reflex_rows
    diff_by_qid = {row["qid"]: row["difficulty"] for row in dataset_rows}

    for row in all_rows:
        row["difficulty"] = diff_by_qid.get(row.get("qid", ""), "unknown")
        row["reflection_count"] = len(row.get("reflections", []))
    return pd.DataFrame(all_rows)


def _export_results_csv(df: pd.DataFrame, out_dir: Path) -> Path:
    csv_path = out_dir / "results.csv"
    cols = [
        "qid",
        "difficulty",
        "agent_type",
        "is_correct",
        "attempts",
        "token_estimate",
        "latency_ms",
        "failure_mode",
        "gold_answer",
        "predicted_answer",
        "reflection_count",
    ]
    for col in cols:
        if col not in df.columns:
            df[col] = ""
    df[cols].to_csv(csv_path, index=False, encoding="utf-8")
    return csv_path


def _metric_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=[
                "difficulty",
                "agent_type",
                "count",
                "em",
                "avg_attempts",
                "avg_token_estimate",
                "avg_latency_ms",
            ]
        )
    summary = (
        df.groupby(["difficulty", "agent_type"], as_index=False)
        .agg(
            count=("qid", "count"),
            em=("is_correct", "mean"),
            avg_attempts=("attempts", "mean"),
            avg_token_estimate=("token_estimate", "mean"),
            avg_latency_ms=("latency_ms", "mean"),
        )
        .sort_values(["difficulty", "agent_type"])
    )
    for col in ("em", "avg_attempts", "avg_token_estimate", "avg_latency_ms"):
        summary[col] = summary[col].round(4)
    return summary


def _save_chart(
    summary: pd.DataFrame, metric: str, ylabel: str, title: str, out_path: Path
) -> None:
    if summary.empty:
        return
    pivot = summary.pivot(index="difficulty", columns="agent_type", values=metric).reindex(
        list(DIFFICULTIES)
    )
    ax = pivot.plot(kind="bar", figsize=(8, 4))
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Difficulty")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=140)
    plt.close()


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def _write_difficulty_reports(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    outputs: list[Path] = []
    for diff in DIFFICULTIES:
        sub = df[df["difficulty"] == diff].copy()
        report_json = out_dir / f"report_{diff}.json"
        report_md = out_dir / f"report_{diff}.md"

        summary = _metric_table(sub).to_dict(orient="records")
        fail_counts = (
            sub.groupby(["agent_type", "failure_mode"])
            .size()
            .reset_index(name="count")
            .to_dict(orient="records")
            if not sub.empty
            else []
        )
        payload = {"difficulty": diff, "num_rows": int(len(sub)), "summary": summary, "failure_modes": fail_counts}
        report_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        md = [
            f"# Difficulty Report: {diff}",
            "",
            f"- Rows: {len(sub)}",
            "",
            "## Summary",
            _df_to_markdown(_metric_table(sub)),
            "",
            "## Failure Modes",
            _df_to_markdown(
                pd.DataFrame(fail_counts) if fail_counts else pd.DataFrame(columns=["agent_type", "failure_mode", "count"])
            ),
            "",
        ]
        report_md.write_text("\n".join(md), encoding="utf-8")
        outputs.extend([report_json, report_md])
    return outputs


def _write_master_report(
    out_dir: Path,
    summary: pd.DataFrame,
    chart_paths: list[Path],
    quota_desc: str,
    dataset_path: Path,
    results_csv: Path,
) -> Path:
    rel_chart_lines = "\n".join(f"- {p.name}" for p in chart_paths)
    md = [
        "# Stratified HotpotQA Report",
        "",
        f"- Sample strategy: {quota_desc}",
        f"- Dataset file: {dataset_path}",
        f"- Result table: {results_csv}",
        "",
        "## Overall Summary by Difficulty x Agent",
        _df_to_markdown(summary),
        "",
        "## Charts",
        rel_chart_lines if rel_chart_lines else "_No chart generated._",
        "",
        "## Per-Difficulty Reports",
        "- report_easy.md / report_easy.json",
        "- report_medium.md / report_medium.json",
        "- report_hard.md / report_hard.json",
        "",
    ]
    path = out_dir / "report_stratified.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


def _print_overall_summary(summary: pd.DataFrame) -> None:
    print("\nSummary by difficulty and agent:")
    if summary.empty:
        print("No rows.")
        return
    for diff in DIFFICULTIES:
        sub = summary[summary["difficulty"] == diff]
        if sub.empty:
            continue
        print(f"\n{diff.upper()}:")
        for _, row in sub.iterrows():
            print(
                f"  {row['agent_type']}: EM={row['em']}, attempts={row['avg_attempts']}, "
                f"tokens={row['avg_token_estimate']}, latency_ms={row['avg_latency_ms']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample stratified HotpotQA and run real benchmark with reports."
    )
    parser.add_argument("--easy", type=int, default=30, help="Number of easy samples.")
    parser.add_argument("--medium", type=int, default=40, help="Number of medium samples.")
    parser.add_argument("--hard", type=int, default=40, help="Number of hard samples.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--split", default="validation", help="Dataset split.")
    parser.add_argument(
        "--dataset-out",
        default="data/hotpot_hf_stratified_110.json",
        help="Output path for converted dataset.",
    )
    parser.add_argument(
        "--benchmark-out-dir",
        default="outputs/real_hotpotqa_stratified",
        help="Output directory for benchmark artifacts.",
    )
    parser.add_argument(
        "--reflexion-attempts", type=int, default=3, help="Max attempts for Reflexion agent."
    )
    parser.add_argument(
        "--skip-benchmark",
        action="store_true",
        help="Only export sampled dataset, do not run benchmark.",
    )
    args = parser.parse_args()
    load_dotenv()

    quotas = {"easy": args.easy, "medium": args.medium, "hard": args.hard}
    quota_desc = f"easy={quotas['easy']}, medium={quotas['medium']}, hard={quotas['hard']}"

    print("Loading dataset hotpotqa/hotpot_qa (distractor)...")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=args.split)
    sampled = _sample_by_difficulty(ds, quotas, seed=args.seed)

    converted = []
    total_n = sum(quotas.values())
    for row in tqdm(sampled, total=total_n, desc="Converting samples", unit="sample"):
        converted.append(_convert_row(row))

    out_dataset = Path(args.dataset_out)
    out_dataset.parent.mkdir(parents=True, exist_ok=True)
    out_dataset.write_text(json.dumps(converted, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(converted)} stratified samples to {out_dataset}")

    if args.skip_benchmark:
        print("Skipped benchmark run.")
        return

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Put it in .env first.")

    env = os.environ.copy()
    env["USE_MOCK"] = "0"
    cmd = [
        sys.executable,
        "run_benchmark.py",
        "--dataset",
        str(out_dataset),
        "--out-dir",
        args.benchmark_out_dir,
        "--reflexion-attempts",
        str(args.reflexion_attempts),
    ]
    print("Running benchmark with real OpenAI runtime...")
    subprocess.run(cmd, check=True, env=env)

    out_dir = Path(args.benchmark_out_dir)
    report_path = out_dir / "report.json"
    if not report_path.exists():
        raise RuntimeError(f"Missing report after benchmark: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    df = _build_run_dataframe(out_dir, converted)
    results_csv = _export_results_csv(df, out_dir)
    summary = _metric_table(df)

    charts_dir = out_dir / "charts"
    chart_paths = [
        charts_dir / "em_by_difficulty.png",
        charts_dir / "latency_by_difficulty.png",
        charts_dir / "tokens_by_difficulty.png",
    ]
    _save_chart(summary, "em", "Exact Match", "EM by Difficulty", chart_paths[0])
    _save_chart(summary, "avg_latency_ms", "Latency (ms)", "Latency by Difficulty", chart_paths[1])
    _save_chart(
        summary,
        "avg_token_estimate",
        "Token Estimate",
        "Token Usage by Difficulty",
        chart_paths[2],
    )

    outputs = _write_difficulty_reports(df, out_dir)
    master_report = _write_master_report(
        out_dir=out_dir,
        summary=summary,
        chart_paths=chart_paths,
        quota_desc=quota_desc,
        dataset_path=out_dataset,
        results_csv=results_csv,
    )

    print("\nBenchmark finished.")
    print(f"Main report JSON: {report_path}")
    print(f"Main report MD:   {out_dir / 'report.md'}")
    print(f"Stratified MD:    {master_report}")
    print(f"Results CSV:      {results_csv}")
    print("Per-difficulty reports:")
    for p in outputs:
        print(f"  - {p}")
    print("Charts:")
    for p in chart_paths:
        print(f"  - {p}")

    print("\nOriginal benchmark summary:")
    print(json.dumps(report.get("summary", {}), indent=2, ensure_ascii=False))
    _print_overall_summary(summary)


if __name__ == "__main__":
    main()
