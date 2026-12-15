
"""
11.16 - Targeted SFT Dataset Quality Audit

CPU only. No training or model inference.

Audit groups:
  - 100 unclassified train prompts
  - 50 very short supervised answers
  - 50 low supervision-ratio examples
  - 50 mathematics examples
  - 50 programming examples
  - 50 ML technical examples
  - up to 50 repeated prompts with multiple answers
  - all shared Train/Validation prompts

Test split:
  Only inspect prompt hashes and row indices.
  Do not reveal test answers.

Output:
  ~/Levi/trl/runs/sft_data_audit/
"""

import argparse
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path.home() / "Levi"
DATA_DIR = ROOT / "datasets/align_anything_zh/processed/filtered"
MODEL_DIR = ROOT / "models/Qwen2.5-0.5B-Instruct"
OUT_DIR = ROOT / "trl/runs/sft_data_audit"

PATHS = {
    "train": DATA_DIR / "train_filtered.jsonl",
    "validation": DATA_DIR / "validation_filtered.jsonl",
    "test": DATA_DIR / "test_filtered.jsonl",
}

EXPECTED_ROWS = {
    "train": 100939,
    "validation": 2059,
    "test": 1040,
}

SEED = 42

QUOTAS = {
    "unclassified": 100,
    "short_answer": 50,
    "low_supervision_ratio": 50,
    "math": 50,
    "programming": 50,
    "ml_technical": 50,
}

TASK_RULES = {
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
    "json_structured": [
        r"json", r"结构化", r"键值",
        r"转换为.*对象", r"输出.*字段",
        r"合法.*格式",
    ],
}

RULES = {
    key: [
        re.compile(pattern, re.IGNORECASE)
        for pattern in values
    ]
    for key, values in TASK_RULES.items()
}


# ============================================================
# 1. Hash and classification
# ============================================================

def token_hash(tokens):
    content = json.dumps(
        tokens,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def classify(prompt):
    return [
        name
        for name, patterns in RULES.items()
        if any(pattern.search(prompt) for pattern in patterns)
    ]


# ============================================================
# 2. Deterministic reservoir sampling
# ============================================================

class Reservoir:
    def __init__(self, capacity, seed):
        self.capacity = capacity
        self.random = random.Random(seed)
        self.seen = 0
        self.items = []

    def add(self, value):
        self.seen += 1

        if len(self.items) < self.capacity:
            self.items.append(value)
            return

        position = self.random.randrange(self.seen)

        if position < self.capacity:
            self.items[position] = value


# ============================================================
# 3. Parse sample metadata
# ============================================================

def extract_metadata(obj, index, offset):
    ids = obj["input_ids"]
    labels = obj["labels"]
    mask = obj["attention_mask"]

    if not (
        isinstance(ids, list)
        and isinstance(labels, list)
        and isinstance(mask, list)
        and len(ids) == len(labels) == len(mask)
        and len(ids) >= 2
    ):
        raise ValueError(f"Invalid record at row {index}")

    positions = [
        i for i in range(1, len(labels))
        if labels[i] != -100
    ]

    if not positions:
        raise ValueError(
            f"No supervised tokens at row {index}"
        )

    first = positions[0]
    prompt_ids = ids[:first]
    answer_ids = [labels[i] for i in positions]

    return {
        "row": index,
        "offset": offset,
        "sequence_tokens": len(ids),
        "prompt_tokens": len(prompt_ids),
        "supervised_tokens": len(answer_ids),
        "supervision_ratio": (
            len(answer_ids) / (len(ids) - 1)
        ),
        "prompt_hash": token_hash(prompt_ids),
        "answer_hash": token_hash(answer_ids),
        "first_supervised_position": first,
        "noncontiguous_labels": any(
            value == -100 for value in labels[first:]
        ),
        "invalid_attention_mask": any(
            value != 1 for value in mask
        ),
        "invalid_label_alignment": any(
            label != -100 and label != token
            for label, token in zip(labels, ids)
        ),
    }


# ============================================================
# 4. Scan all datasets
# ============================================================

def scan_split(name, tokenizer, reservoirs=None):
    path = PATHS[name]

    if not path.is_file():
        raise FileNotFoundError(path)

    records = []
    prompt_groups = defaultdict(list)

    start = time.perf_counter()

    with open(path, "rb") as file:
        row = 0

        while True:
            offset = file.tell()
            line = file.readline()

            if not line:
                break

            if not line.strip():
                raise ValueError(
                    f"Blank line in {name}, row {row}"
                )

            obj = json.loads(line)
            meta = extract_metadata(obj, row, offset)

            records.append(meta)
            prompt_groups[meta["prompt_hash"]].append(row)

            if name == "train":
                first = meta["first_supervised_position"]

                prompt_text = tokenizer.decode(
                    obj["input_ids"][:first],
                    skip_special_tokens=True,
                )

                categories = classify(prompt_text)

                matched = []

                if not categories:
                    matched.append("unclassified")

                if meta["supervised_tokens"] < 8:
                    matched.append("short_answer")

                if meta["supervision_ratio"] < 0.10:
                    matched.append("low_supervision_ratio")

                for category in (
                    "math",
                    "programming",
                    "ml_technical",
                ):
                    if category in categories:
                        matched.append(category)

                for category in matched:
                    reservoirs[category].add(row)

            row += 1

            if row % 20000 == 0:
                print(
                    f"[{name}] scanned {row:,}",
                    flush=True,
                )

    if len(records) != EXPECTED_ROWS[name]:
        raise RuntimeError(
            f"{name}: expected {EXPECTED_ROWS[name]} rows, "
            f"got {len(records)}"
        )

    seconds = time.perf_counter() - start

    print(
        f"[{name}] completed: {len(records):,} rows, "
        f"{seconds:.2f}s",
        flush=True,
    )

    return records, prompt_groups, seconds


# ============================================================
# 5. Read selected samples only
# ============================================================

def read_sample(split, meta, tokenizer):
    with open(PATHS[split], "rb") as file:
        file.seek(meta["offset"])
        obj = json.loads(file.readline())

    ids = obj["input_ids"]
    labels = obj["labels"]

    first = meta["first_supervised_position"]

    prompt_ids = ids[:first]
    answer_ids = [
        labels[i]
        for i in range(1, len(labels))
        if labels[i] != -100
    ]

    prompt_text = tokenizer.decode(
        prompt_ids,
        skip_special_tokens=True,
    ).strip()

    answer_text = tokenizer.decode(
        answer_ids,
        skip_special_tokens=True,
    ).strip()

    return {
        "split": split,
        "row": meta["row"],
        "sequence_tokens": meta["sequence_tokens"],
        "prompt_tokens": meta["prompt_tokens"],
        "supervised_tokens": meta["supervised_tokens"],
        "supervision_ratio": round(
            meta["supervision_ratio"], 6
        ),
        "prompt_hash": meta["prompt_hash"],
        "answer_hash": meta["answer_hash"],
        "noncontiguous_labels": meta[
            "noncontiguous_labels"
        ],
        "invalid_attention_mask": meta[
            "invalid_attention_mask"
        ],
        "invalid_label_alignment": meta[
            "invalid_label_alignment"
        ],
        "prompt": prompt_text,
        "answer": answer_text,
    }


# ============================================================
# 6. Build audit groups
# ============================================================

def build_audit(
    records,
    groups,
    reservoirs,
    tokenizer,
    limit,
):
    rng = random.Random(SEED)

    train = records["train"]
    validation = records["validation"]
    test = records["test"]

    train_groups = groups["train"]
    val_groups = groups["validation"]
    test_groups = groups["test"]

    audit = {}
    source_counts = {}

    # A. Stratified samples
    for name, reservoir in reservoirs.items():
        selected_rows = sorted(reservoir.items)

        audit[name] = [
            read_sample("train", train[row], tokenizer)
            for row in selected_rows
        ]

        source_counts[name] = reservoir.seen

    # B. Same prompt with multiple distinct answers
    candidate_hashes = []

    for prompt_hash, rows in train_groups.items():
        answer_hashes = {
            train[row]["answer_hash"]
            for row in rows
        }

        if len(answer_hashes) > 1:
            candidate_hashes.append(prompt_hash)

    candidate_hashes.sort()

    selected_hashes = rng.sample(
        candidate_hashes,
        min(limit, len(candidate_hashes))
    )

    repeated_groups = []

    for prompt_hash in selected_hashes:
        seen_answers = set()
        selected = []

        for row in train_groups[prompt_hash]:
            answer_hash = train[row]["answer_hash"]

            if answer_hash in seen_answers:
                continue

            seen_answers.add(answer_hash)

            selected.append(
                read_sample(
                    "train",
                    train[row],
                    tokenizer
                )
            )

            if len(selected) >= 3:
                break

        repeated_groups.append({
            "prompt_hash": prompt_hash,
            "total_rows": len(train_groups[prompt_hash]),
            "distinct_answers": len({
                train[row]["answer_hash"]
                for row in train_groups[prompt_hash]
            }),
            "examples": selected,
        })

    audit["multiple_answers"] = repeated_groups
    source_counts["multiple_answers"] = len(
        candidate_hashes
    )

    # C. All shared Train / Validation prompts
    shared_train_val = sorted(
        set(train_groups) & set(val_groups)
    )

    overlaps = []

    for prompt_hash in shared_train_val:
        train_rows = train_groups[prompt_hash]
        val_rows = val_groups[prompt_hash]

        overlaps.append({
            "prompt_hash": prompt_hash,
            "train_row_count": len(train_rows),
            "validation_row_count": len(val_rows),
            "train_examples": [
                read_sample("train", train[row], tokenizer)
                for row in train_rows[:2]
            ],
            "validation_examples": [
                read_sample(
                    "validation",
                    validation[row],
                    tokenizer
                )
                for row in val_rows[:2]
            ],
            "shared_answer_hash": bool(
                {
                    train[row]["answer_hash"]
                    for row in train_rows
                } & {
                    validation[row]["answer_hash"]
                    for row in val_rows
                }
            ),
        })

    audit["train_validation_overlap"] = overlaps
    source_counts["train_validation_overlap"] = len(
        shared_train_val
    )

    # D. Test split: indices and hashes only.
    # No test prompts or answers are decoded or exported.
    shared_train_test = sorted(
        set(train_groups) & set(test_groups)
    )

    test_overlap_metadata = []

    for prompt_hash in shared_train_test:
        test_overlap_metadata.append({
            "prompt_hash": prompt_hash,
            "train_rows": train_groups[prompt_hash][:5],
            "test_rows": test_groups[prompt_hash][:5],
            "train_row_count": len(train_groups[prompt_hash]),
            "test_row_count": len(test_groups[prompt_hash]),
        })

    audit["train_test_overlap_metadata"] = (
        test_overlap_metadata
    )
    source_counts["train_test_overlap"] = len(
        shared_train_test
    )

    return audit, source_counts


# ============================================================
# 7. Human-readable report
# ============================================================

def make_text_report(audit, source_counts):
    lines = []

    def add(value=""):
        lines.append(str(value))

    add("=" * 80)
    add("36 - TARGETED SFT DATA QUALITY AUDIT")
    add("=" * 80)

    add("")
    add("WARNING: FLAGGED DOES NOT MEAN INCORRECT.")
    add("Task labels are keyword-based estimates.")
    add("Test answers are intentionally excluded.")

    section_names = [
        "unclassified",
        "short_answer",
        "low_supervision_ratio",
        "math",
        "programming",
        "ml_technical",
    ]

    for category in section_names:
        examples = audit[category]

        add("")
        add("=" * 80)
        add(
            f"CATEGORY: {category} | "
            f"Total candidates={source_counts[category]} | "
            f"Selected={len(examples)}"
        )
        add("=" * 80)

        for number, sample in enumerate(examples, 1):
            add("")
            add("-" * 80)
            add(
                f"[{number}] Train row={sample['row']} | "
                f"Seq={sample['sequence_tokens']} | "
                f"Prompt={sample['prompt_tokens']} | "
                f"Supervised={sample['supervised_tokens']} | "
                f"Ratio={sample['supervision_ratio']}"
            )

            add("PROMPT:")
            add(sample["prompt"])

            add("ANSWER:")
            add(sample["answer"])

            if sample["noncontiguous_labels"]:
                add("[CHECK] Noncontiguous supervision")

            if sample["invalid_label_alignment"]:
                add("[CHECK] Label / input mismatch")

    add("")
    add("=" * 80)
    add("MULTIPLE DISTINCT ANSWERS FOR THE SAME PROMPT")
    add("=" * 80)

    for index, group in enumerate(
        audit["multiple_answers"], 1
    ):
        add("")
        add(
            f"[{index}] Hash={group['prompt_hash'][:16]} | "
            f"Rows={group['total_rows']} | "
            f"Distinct answers={group['distinct_answers']}"
        )

        for example in group["examples"]:
            add(f"Train row={example['row']}")
            add("PROMPT:")
            add(example["prompt"])
            add("ANSWER:")
            add(example["answer"])
            add("-" * 40)

    add("")
    add("=" * 80)
    add("TRAIN - VALIDATION SHARED PROMPTS")
    add("=" * 80)

    for index, group in enumerate(
        audit["train_validation_overlap"], 1
    ):
        add("")
        add(
            f"[{index}] Hash={group['prompt_hash'][:16]} | "
            f"Train rows={group['train_row_count']} | "
            f"Validation rows={group['validation_row_count']} | "
            f"Shared answer hash={group['shared_answer_hash']}"
        )

        for item in group["train_examples"]:
            add(f"TRAIN row={item['row']}")
            add("PROMPT:")
            add(item["prompt"])
            add("ANSWER:")
            add(item["answer"])

        for item in group["validation_examples"]:
            add(f"VALIDATION row={item['row']}")
            add("PROMPT:")
            add(item["prompt"])
            add("ANSWER:")
            add(item["answer"])

    add("")
    add("=" * 80)
    add("TRAIN - TEST SHARED PROMPTS: METADATA ONLY")
    add("=" * 80)

    for item in audit["train_test_overlap_metadata"]:
        add(
            f"Hash={item['prompt_hash'][:16]} | "
            f"Train rows={item['train_rows']} | "
            f"Test rows={item['test_rows']}"
        )

    add("")
    add("No automatic data cleaning has been performed.")
    add("Review suspicious examples before changing datasets.")

    return "\n".join(lines) + "\n"


# ============================================================
# 8. Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--multi-answer-limit",
        type=int,
        default=50,
    )

    args = parser.parse_args()

    if args.multi_answer_limit <= 0:
        parser.error("--multi-answer-limit must be positive")

    start = time.perf_counter()

    if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {OUT_DIR}"
        )

    print("=" * 80)
    print("11.16 - TARGETED SFT DATA AUDIT")
    print("=" * 80)
    print("CPU only")
    print("Seed:", SEED)

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        use_fast=True,
    )

    reservoirs = {
        name: Reservoir(
            quota,
            seed=SEED + index * 1009,
        )
        for index, (name, quota) in enumerate(
            QUOTAS.items()
        )
    }

    records = {}
    groups = {}
    scan_seconds = {}

    for split in ("train", "validation", "test"):
        r, g, elapsed = scan_split(
            split,
            tokenizer,
            reservoirs,
        )

        records[split] = r
        groups[split] = g
        scan_seconds[split] = elapsed

    audit, counts = build_audit(
        records,
        groups,
        reservoirs,
        tokenizer,
        args.multi_answer_limit,
    )

    report_text = make_text_report(audit, counts)

    duration = time.perf_counter() - start

    report = {
        "experiment": 36,
        "status": "completed",
        "seed": SEED,
        "dataset_rows": {
            name: len(items)
            for name, items in records.items()
        },
        "candidate_counts": counts,
        "selected_counts": {
            name: len(items)
            for name, items in audit.items()
        },
        "scan_seconds": scan_seconds,
        "total_runtime_seconds": duration,
        "interpretation": (
            "All task classes and suspicious groups "
            "require human review. No samples were removed."
        ),
        "audit": audit,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    json_path = OUT_DIR / "audit_report.json"
    text_path = OUT_DIR / "audit_samples.txt"
    summary_path = OUT_DIR / "audit_summary.txt"

    for path in (json_path, text_path, summary_path):
        if path.exists():
            raise FileExistsError(path)

    with open(json_path, "x", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(text_path, "x", encoding="utf-8") as f:
        f.write(report_text)

    summary = [
        "=" * 75,
        "36 - TARGETED DATA AUDIT SUMMARY",
        "=" * 75,
        "",
    ]

    for category, number in counts.items():
        summary.append(
            f"{category:28s} | "
            f"Candidates={number:7d} | "
            f"Selected={len(audit.get(category, [])):4d}"
        )

    summary.extend([
        "",
        f"Total runtime: {duration:.2f}s",
        f"JSON report: {json_path}",
        f"Text report: {text_path}",
        "No original dataset files modified.",
        "Audit status: SUCCESS",
    ])

    summary_text = "\n".join(summary) + "\n"

    with open(summary_path, "x", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n" + summary_text, flush=True)


if __name__ == "__main__":
    main()
