
"""
11.15 - SFT Dataset Quality and Task Distribution

CPU-only analysis of:
    train_filtered.jsonl
    validation_filtered.jsonl
    test_filtered.jsonl

No training and no model inference.

Outputs:
    runs/sft_dataset_analysis/analysis_report.json
    runs/sft_dataset_analysis/analysis_summary.txt

Optional smoke test:
    python learning/35_sft_dataset_quality_analysis.py --limit 1000
"""

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path.home() / "Levi"

DATA_DIR = (
    ROOT / "datasets/align_anything_zh/processed/filtered"
)

MODEL_DIR = ROOT / "models/Qwen2.5-0.5B-Instruct"

DATASETS = {
    "train": DATA_DIR / "train_filtered.jsonl",
    "validation": DATA_DIR / "validation_filtered.jsonl",
    "test": DATA_DIR / "test_filtered.jsonl",
}

EXPECTED = {
    "train": 100939,
    "validation": 2059,
    "test": 1040,
}

OUTPUT_DIR = ROOT / "trl/runs/sft_dataset_analysis"
MAX_LENGTH = 1024

LENGTH_BINS = [
    (0, 64),
    (65, 128),
    (129, 256),
    (257, 512),
    (513, 768),
    (769, 1024),
    (1025, 10**9),
]

# These are multi-label heuristic rules.
# They are not ground-truth task annotations.
TASK_PATTERNS = {
    "math": [
        r"计算", r"数学", r"方程", r"求解",
        r"多少次", r"多少条", r"概率",
        r"百分比", r"求和", r"推导",
        r"\b\d+\s*[\+\-\*/]\s*\d+\b",
    ],
    "programming": [
        r"代码", r"编程", r"python", r"java",
        r"javascript", r"c\+\+", r"函数",
        r"算法", r"debug", r"报错",
        r"程序", r"leetcode", r"sql",
    ],
    "ml_technical": [
        r"机器学习", r"深度学习", r"神经网络",
        r"梯度", r"模型训练", r"分布式",
        r"大语言模型", r"微调", r"训练loss",
        r"验证loss", r"pytorch", r"ddp",
        r"transformer", r"attention",
        r"batch size", r"optimizer",
        r"\bsft\b", r"\brlhf\b",
    ],
    "json_structured": [
        r"json", r"结构化", r"键值",
        r"转换为.*对象", r"输出.*字段",
        r"合法.*格式",
    ],
    "summarization": [
        r"总结", r"概括", r"摘要",
        r"提炼", r"归纳", r"缩写",
    ],
    "writing": [
        r"写一段", r"写一篇", r"润色",
        r"改写", r"自我介绍", r"邮件",
        r"作文", r"求职", r"文案",
    ],
    "translation": [
        r"翻译", r"译成", r"译为",
        r"translate", r"中译英", r"英译中",
    ],
}

COMPILED_RULES = {
    name: [
        re.compile(pattern, re.IGNORECASE)
        for pattern in patterns
    ]
    for name, patterns in TASK_PATTERNS.items()
}


def digest(obj):
    data = json.dumps(
        obj,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def percentiles(values):
    if not values:
        return {}

    ordered = sorted(values)
    n = len(ordered)

    def at(p):
        index = max(0, math.ceil(n * p) - 1)
        return ordered[index]

    return {
        "min": ordered[0],
        "mean": round(sum(ordered) / n, 4),
        "p50": at(0.50),
        "p90": at(0.90),
        "p95": at(0.95),
        "p99": at(0.99),
        "max": ordered[-1],
    }


def length_histogram(values):
    result = {}

    for lo, hi in LENGTH_BINS:
        label = f"{lo}-{hi}"
        result[label] = sum(
            lo <= value <= hi for value in values
        )

    return result


def classify_tasks(prompt):
    result = []
    text = prompt.lower()

    for name, rules in COMPILED_RULES.items():
        if any(rule.search(text) for rule in rules):
            result.append(name)

    return result or ["other_unclassified"]


def detect_answer_format(answer):
    value = answer.strip()
    formats = []

    if "```" in value:
        formats.append("markdown_code_fence")

    if re.search(
        r"(?m)^\s*(def |class |import |from \w+ import )",
        value
    ):
        formats.append("python_like_code")

    if re.search(
        r"(?m)^\s*#{1,6}\s+\S",
        value
    ):
        formats.append("markdown_headings")

    if re.search(
        r"(?m)^\s*(?:[-*]|\d+[.)])\s+\S",
        value
    ):
        formats.append("list_format")

    try:
        parsed = json.loads(value)
        if isinstance(parsed, (dict, list)):
            formats.append("raw_json")
    except (ValueError, TypeError):
        pass

    if value.startswith("```json"):
        formats.append("fenced_json")

    return formats or ["plain_or_other"]


def analyze_dataset(name, path, tokenizer, limit=None):
    print(f"\n[DATASET] {name}", flush=True)
    print("Path:", path, flush=True)

    if not path.is_file():
        raise FileNotFoundError(path)

    stats = Counter()
    tasks = Counter()
    formats = Counter()
    issues = Counter()

    lengths = []
    prompt_lengths = []
    supervised_lengths = []
    supervised_ratios = []

    full_hashes = Counter()
    prompt_hashes = Counter()
    answer_hashes = Counter()

    prompt_to_answers = defaultdict(set)

    # Local indices for inspecting flagged examples.
    # We save indices, not raw private text.
    issue_examples = defaultdict(list)

    start = time.perf_counter()

    with open(path, encoding="utf-8") as f:
        for row_index, line in enumerate(f):

            if limit is not None and stats["rows"] >= limit:
                break

            if not line.strip():
                issues["blank_jsonl_line"] += 1
                continue

            stats["rows"] += 1

            try:
                obj = json.loads(line)

                ids = obj["input_ids"]
                labels = obj["labels"]
                mask = obj["attention_mask"]

                if not (
                    isinstance(ids, list)
                    and isinstance(labels, list)
                    and isinstance(mask, list)
                ):
                    raise ValueError("Expected list fields")

                if not (
                    len(ids) == len(labels) == len(mask)
                ):
                    raise ValueError("Mismatched lengths")

                if len(ids) < 2:
                    raise ValueError("Sequence too short")

            except (ValueError, KeyError, TypeError) as exc:
                issues["invalid_record"] += 1
                if len(issue_examples["invalid_record"]) < 10:
                    issue_examples["invalid_record"].append({
                        "row": row_index,
                        "reason": str(exc),
                    })
                continue

            stats["valid_rows"] += 1

            seq_len = len(ids)

            lengths.append(seq_len)

            if seq_len > MAX_LENGTH:
                issues["sequence_over_1024"] += 1

            if any(x != 1 for x in mask):
                issues["nontrivial_attention_mask"] += 1

            if any(
                x != -100 and x != token_id
                for x, token_id in zip(labels, ids)
            ):
                issues["label_token_mismatch"] += 1

            supervised_positions = [
                i for i in range(1, len(labels))
                if labels[i] != -100
            ]

            if not supervised_positions:
                issues["zero_supervised_targets"] += 1
                continue

            first = supervised_positions[0]

            prompt_ids = ids[:first]

            # Target tokens used in causal-LM loss.
            supervised_ids = [
                labels[i]
                for i in supervised_positions
            ]

            prompt_len = len(prompt_ids)
            supervised_len = len(supervised_ids)

            prompt_lengths.append(prompt_len)
            supervised_lengths.append(supervised_len)

            ratio = supervised_len / (seq_len - 1)
            supervised_ratios.append(ratio)

            if supervised_len < 8:
                issues["supervised_tokens_lt_8"] += 1

            if ratio < 0.10:
                issues["supervised_ratio_lt_10pct"] += 1

            if ratio > 0.90:
                issues["supervised_ratio_gt_90pct"] += 1

            # Prompt masking should usually be one prefix,
            # followed by a contiguous supervised answer.
            if any(
                x == -100 for x in labels[first:]
            ):
                issues["masked_tokens_inside_answer_region"] += 1
                if (
                    len(
                        issue_examples[
                            "masked_tokens_inside_answer_region"
                        ]
                    ) < 10
                ):
                    issue_examples[
                        "masked_tokens_inside_answer_region"
                    ].append({"row": row_index})

            full_key = digest([ids, mask, labels])
            prompt_key = digest(prompt_ids)
            answer_key = digest(supervised_ids)

            full_hashes[full_key] += 1
            prompt_hashes[prompt_key] += 1
            answer_hashes[answer_key] += 1

            prompt_to_answers[prompt_key].add(answer_key)

            # Decode prompt and supervised answer separately.
            prompt_text = tokenizer.decode(
                prompt_ids,
                skip_special_tokens=True
            )

            answer_text = tokenizer.decode(
                supervised_ids,
                skip_special_tokens=True
            )

            for category in classify_tasks(prompt_text):
                tasks[category] += 1

            for fmt in detect_answer_format(answer_text):
                formats[fmt] += 1

            if not answer_text.strip():
                issues["decoded_empty_answer"] += 1

            if row_index % 10000 == 0 and row_index:
                print(
                    f"  scanned rows: {row_index:,}",
                    flush=True
                )

    def repeated_rows(counter):
        return sum(
            count - 1
            for count in counter.values()
            if count > 1
        )

    duplicate_full = repeated_rows(full_hashes)
    duplicate_prompt = repeated_rows(prompt_hashes)
    duplicate_answer = repeated_rows(answer_hashes)

    prompt_conflicts = sum(
        len(answer_set) > 1
        for answer_set in prompt_to_answers.values()
    )

    elapsed = time.perf_counter() - start

    print(
        f"Finished {name}: "
        f"{stats['rows']:,} rows, "
        f"{elapsed:.2f}s",
        flush=True
    )

    report = {
        "dataset": name,
        "path": str(path),
        "rows": stats["rows"],
        "valid_rows": stats["valid_rows"],
        "analyzed_rows": len(supervised_lengths),
        "sequence_length": percentiles(lengths),
        "prompt_length": percentiles(prompt_lengths),
        "supervised_length": percentiles(supervised_lengths),
        "supervised_ratio": percentiles(supervised_ratios),
        "sequence_length_histogram": length_histogram(lengths),
        "task_counts_heuristic": dict(tasks),
        "answer_format_counts_heuristic": dict(formats),
        "issues": dict(issues),
        "duplicate_full_extra_rows": duplicate_full,
        "duplicate_prompt_extra_rows": duplicate_prompt,
        "duplicate_answer_extra_rows": duplicate_answer,
        "prompts_with_multiple_exact_answers": prompt_conflicts,
        "unique_full_samples": len(full_hashes),
        "unique_prompts": len(prompt_hashes),
        "unique_answers": len(answer_hashes),
        "issue_examples": dict(issue_examples),
        "analysis_seconds": elapsed,
    }

    fingerprints = {
        "full": set(full_hashes),
        "prompt": set(prompt_hashes),
        "answer": set(answer_hashes),
    }

    return report, fingerprints


def cross_split_overlap(fingerprints):
    pairs = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]

    results = {}

    for a, b in pairs:
        key = f"{a}_vs_{b}"
        results[key] = {}

        for kind in ("full", "prompt", "answer"):
            overlap = (
                fingerprints[a][kind]
                & fingerprints[b][kind]
            )
            results[key][f"shared_unique_{kind}"] = len(overlap)

    return results


def make_text_summary(report):
    lines = []
    lines.append("=" * 78)
    lines.append("11.15 - SFT DATASET QUALITY ANALYSIS")
    lines.append("=" * 78)
    lines.append("")

    for name, data in report["datasets"].items():
        lines.append("-" * 78)
        lines.append(f"DATASET: {name}")
        lines.append("-" * 78)

        lines.append(f"Rows: {data['rows']}")
        lines.append(f"Valid rows: {data['valid_rows']}")
        lines.append(f"Analyzed rows: {data['analyzed_rows']}")

        for field in (
            "sequence_length",
            "prompt_length",
            "supervised_length",
            "supervised_ratio",
        ):
            lines.append(f"{field}: {data[field]}")

        lines.append(
            "Exact duplicate full extra rows: "
            f"{data['duplicate_full_extra_rows']}"
        )
        lines.append(
            "Exact duplicate prompt extra rows: "
            f"{data['duplicate_prompt_extra_rows']}"
        )
        lines.append(
            "Exact duplicate answer extra rows: "
            f"{data['duplicate_answer_extra_rows']}"
        )
        lines.append(
            "Prompts with multiple exact answers: "
            f"{data['prompts_with_multiple_exact_answers']}"
        )

        lines.append("")

        lines.append("TASK DISTRIBUTION (HEURISTIC)")
        denominator = max(data["analyzed_rows"], 1)

        for task, count in sorted(
            data["task_counts_heuristic"].items(),
            key=lambda x: -x[1]
        ):
            lines.append(
                f"  {task:22s}: {count:7d} "
                f"({count / denominator * 100:.2f}%)"
            )

        lines.append("")
        lines.append("ANSWER FORMATS (HEURISTIC)")

        for fmt, count in sorted(
            data["answer_format_counts_heuristic"].items(),
            key=lambda x: -x[1]
        ):
            lines.append(f"  {fmt:22s}: {count:7d}")

        lines.append("")
        lines.append("POTENTIAL ISSUES")

        if not data["issues"]:
            lines.append("  No rule-based issues detected.")

        for issue, count in sorted(data["issues"].items()):
            lines.append(f"  {issue}: {count}")

        lines.append("")

    lines.append("=" * 78)
    lines.append("CROSS-SPLIT EXACT OVERLAP")
    lines.append("=" * 78)

    for name, values in report["cross_split_overlap"].items():
        lines.append(f"{name}: {values}")

    lines.append("")
    lines.append(
        "Caution: task categories are overlapping keyword matches."
    )
    lines.append(
        "Exact hashes do not detect semantic or near duplicates."
    )
    lines.append(
        "Potential issues require targeted human review."
    )
    lines.append(
        f"Total analysis runtime: "
        f"{report['total_runtime_seconds']:.2f}s"
    )

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional rows per split for smoke testing."
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    start = time.perf_counter()

    print("=" * 78)
    print("11.15 - SFT DATASET QUALITY ANALYSIS")
    print("=" * 78)
    print("CPU-only: no model weights loaded")
    print("Row limit:", args.limit or "FULL DATASET")

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        use_fast=True
    )

    dataset_reports = {}
    fingerprints = {}

    for name, path in DATASETS.items():
        result, hashes = analyze_dataset(
            name, path, tokenizer, args.limit
        )
        dataset_reports[name] = result
        fingerprints[name] = hashes

        if args.limit is None:
            if result["rows"] != EXPECTED[name]:
                raise RuntimeError(
                    f"{name} row count mismatch: "
                    f"expected {EXPECTED[name]}, "
                    f"got {result['rows']}"
                )

    overlap = cross_split_overlap(fingerprints)

    total_seconds = time.perf_counter() - start

    report = {
        "stage": "11.15",
        "mode": "full" if args.limit is None else "sample",
        "sample_limit_per_split": args.limit,
        "datasets": dataset_reports,
        "cross_split_overlap": overlap,
        "total_runtime_seconds": total_seconds,
    }

    text = make_text_summary(report)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.limit is None:
        suffix = ""
    else:
        suffix = f"_sample{args.limit}"

    json_path = (
        OUTPUT_DIR / f"analysis_report{suffix}.json"
    )
    text_path = (
        OUTPUT_DIR / f"analysis_summary{suffix}.txt"
    )

    for path in (json_path, text_path):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing report: {path}"
            )

    with open(json_path, "x", encoding="utf-8") as f:
        json.dump(
            report, f, indent=2, ensure_ascii=False
        )

    with open(text_path, "x", encoding="utf-8") as f:
        f.write(text)

    print("\n" + text)
    print("JSON report:", json_path)
    print("Text report:", text_path)
    print("Analysis status: SUCCESS")


if __name__ == "__main__":
    main()
