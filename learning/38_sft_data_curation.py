
"""
38 - SFT Data Curation and V2 Dataset Builder

Modes:
    --prepare : create human review CSV and details TXT
    --build   : build filtered_v2 after every review decision

Conservative rules:
    - keep valid short answers
    - never filter by broad task keywords
    - remove Train/Validation shared prompts from train
    - remove manually rejected rows
    - never read or modify the test split

CPU only. Original files remain unchanged.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path.home() / "Levi"

SOURCE = ROOT / "datasets/align_anything_zh/processed/filtered"
DEST = ROOT / "datasets/align_anything_zh/processed/filtered_v2"

RUN_DIR = ROOT / "trl/runs/sft_data_curation"
AUDIT36 = ROOT / "trl/runs/sft_data_audit/audit_report.json"

TOKENIZER_DIR = ROOT / "models/Qwen2.5-0.5B-Instruct"

TRAIN = SOURCE / "train_filtered.jsonl"
VAL = SOURCE / "validation_filtered.jsonl"

REVIEW_CSV = RUN_DIR / "review_decisions.csv"
DETAILS_TXT = RUN_DIR / "review_details.txt"
MANIFEST = DEST / "curation_manifest.json"

SEED = 42

# Maximum review cases from each group.
REVIEW_QUOTAS = {
    "unclassified": 15,
    "short_answer": 15,
    "low_supervision_ratio": 15,
    "math": 20,
    "programming": 20,
    "ml_technical": 20,
    "multiple_answers": 20,
}


def digest(value):
    raw = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(raw).hexdigest()


def inspect_record(obj):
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
        raise ValueError("invalid_lengths")

    if len(ids) > 1024:
        raise ValueError("sequence_over_1024")

    if any(x != 1 for x in mask):
        raise ValueError("attention_mask_invalid")

    if any(
        y != -100 and y != x
        for x, y in zip(ids, labels)
    ):
        raise ValueError("label_alignment_invalid")

    supervised = [
        i for i in range(1, len(labels))
        if labels[i] != -100
    ]

    if not supervised:
        raise ValueError("no_supervised_tokens")

    first = supervised[0]

    if any(y != -100 for y in labels[:first]):
        raise ValueError("unexpected_prefix_labels")

    if any(y == -100 for y in labels[first:]):
        raise ValueError("noncontiguous_supervision")

    return {
        "prompt_hash": digest(ids[:first]),
        "prompt_ids": ids[:first],
        "answer_ids": [
            labels[i] for i in supervised
        ],
        "supervised_tokens": len(supervised),
    }


def scan_prompt_hashes(path):
    hashes = set()
    count = 0

    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                raise ValueError("Blank validation line")

            obj = json.loads(line)
            info = inspect_record(obj)
            hashes.add(info["prompt_hash"])
            count += 1

    return hashes, count


def collect_review_cases():
    if not AUDIT36.is_file():
        raise FileNotFoundError(AUDIT36)

    with open(AUDIT36, encoding="utf-8") as f:
        report = json.load(f)

    audit = report["audit"]
    cases = {}

    def add(sample, reason):
        row = int(sample["row"])

        if row not in cases:
            cases[row] = {
                "row": row,
                "reasons": set(),
                "prompt": sample["prompt"],
                "answer": sample["answer"],
            }

        cases[row]["reasons"].add(reason)

    for group, quota in REVIEW_QUOTAS.items():
        if group == "multiple_answers":
            for item in audit[group][:quota]:
                for example in item["examples"]:
                    add(example, "multiple_answers")
        else:
            for example in audit[group][:quota]:
                add(example, group)

    # Known suspicious example from the manual audit.
    # It must still be reviewed; no automatic rejection.
    known_row = 1983

    if known_row not in cases:
        cases[known_row] = {
            "row": known_row,
            "reasons": {"manual_suspect_1983"},
            "prompt": "",
            "answer": "",
        }
    else:
        cases[known_row]["reasons"].add(
            "manual_suspect_1983"
        )

    return cases


def prepare():
    start = time.perf_counter()

    if REVIEW_CSV.exists() or DETAILS_TXT.exists():
        raise FileExistsError(
            "Review files already exist; "
            "refusing to overwrite decisions"
        )

    cases = collect_review_cases()

    tokenizer = AutoTokenizer.from_pretrained(
        str(TOKENIZER_DIR),
        use_fast=True,
    )

    # Read only the original records selected for review.
    wanted = set(cases)

    with open(TRAIN, encoding="utf-8") as f:
        for row, line in enumerate(f):
            if row not in wanted:
                continue

            obj = json.loads(line)
            info = inspect_record(obj)

            cases[row]["prompt"] = tokenizer.decode(
                info["prompt_ids"],
                skip_special_tokens=True,
            )

            cases[row]["answer"] = tokenizer.decode(
                info["answer_ids"],
                skip_special_tokens=True,
            )

    RUN_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "row",
        "reasons",
        "decision",
        "review_note",
        "prompt_preview",
        "answer_preview",
    ]

    with open(
        REVIEW_CSV,
        "x",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in sorted(cases):
            item = cases[row]

            writer.writerow({
                "row": row,
                "reasons": "|".join(
                    sorted(item["reasons"])
                ),
                "decision": "",
                "review_note": "",
                "prompt_preview": item["prompt"][:180],
                "answer_preview": item["answer"][:180],
            })

    with open(
        DETAILS_TXT,
        "x",
        encoding="utf-8",
    ) as f:
        for row in sorted(cases):
            item = cases[row]

            f.write("=" * 78 + "\n")
            f.write(f"ROW: {row}\n")
            f.write(
                "REASONS: "
                + ", ".join(sorted(item["reasons"]))
                + "\n\n"
            )

            f.write("PROMPT:\n")
            f.write(item["prompt"] + "\n\n")

            f.write("ANSWER:\n")
            f.write(item["answer"] + "\n\n")

    elapsed = time.perf_counter() - start

    print("=" * 70)
    print("38 - REVIEW PREPARATION")
    print("=" * 70)
    print("Review cases:", len(cases))
    print("Runtime:", round(elapsed, 2), "s")
    print("CSV:", REVIEW_CSV)
    print("Details:", DETAILS_TXT)
    print("Preparation status: SUCCESS")
    print()
    print("Next: fill decision column with keep or drop.")
    print("Then execute: --build")


def load_decisions():
    if not REVIEW_CSV.is_file():
        raise FileNotFoundError(REVIEW_CSV)

    decisions = {}
    pending = []

    with open(
        REVIEW_CSV,
        encoding="utf-8-sig",
        newline="",
    ) as f:
        reader = csv.DictReader(f)

        for item in reader:
            row = int(item["row"])
            decision = item["decision"].strip().lower()

            if decision not in ("keep", "drop"):
                pending.append(row)
            else:
                decisions[row] = decision

    if pending:
        raise RuntimeError(
            f"{len(pending)} review cases are unfinished. "
            f"First pending rows: {pending[:15]}. "
            "Every decision must be keep or drop."
        )

    return decisions


def build():
    start = time.perf_counter()

    if DEST.exists():
        raise FileExistsError(
            f"Destination already exists: {DEST}"
        )

    decisions = load_decisions()
    manual_drops = {
        row for row, decision in decisions.items()
        if decision == "drop"
    }

    val_hashes, val_rows = scan_prompt_hashes(VAL)

    DEST.mkdir(parents=True, exist_ok=False)

    output_train = DEST / "train_filtered.jsonl"
    output_val = DEST / "validation_filtered.jsonl"

    reasons = Counter()
    source_rows = 0
    retained_rows = 0
    kept_supervised_tokens = 0
    retained_hashes = set()

    try:
        with open(TRAIN, encoding="utf-8") as src:
            with open(
                output_train,
                "x",
                encoding="utf-8",
            ) as dst:
                for row, line in enumerate(src):
                    source_rows += 1

                    if row in manual_drops:
                        reasons["manual_drop"] += 1
                        continue

                    try:
                        obj = json.loads(line)
                        info = inspect_record(obj)
                    except (
                        ValueError,
                        KeyError,
                        TypeError,
                        json.JSONDecodeError,
                    ):
                        reasons["invalid_structure"] += 1
                        continue

                    if info["prompt_hash"] in val_hashes:
                        reasons["shared_validation_prompt"] += 1
                        continue

                    dst.write(line)

                    retained_rows += 1
                    kept_supervised_tokens += (
                        info["supervised_tokens"]
                    )
                    retained_hashes.add(
                        info["prompt_hash"]
                    )

        # Preserve original validation records verbatim.
        shutil.copyfile(VAL, output_val)

        # Independent integrity verification.
        checked_rows = 0

        with open(output_train, encoding="utf-8") as f:
            for line in f:
                inspect_record(json.loads(line))
                checked_rows += 1

        if checked_rows != retained_rows:
            raise RuntimeError("Output train row mismatch")

        output_val_hashes, checked_val_rows = (
            scan_prompt_hashes(output_val)
        )

        if checked_val_rows != val_rows:
            raise RuntimeError(
                "Validation row count changed"
            )

        if retained_hashes & output_val_hashes:
            raise RuntimeError(
                "Train/Validation prompts still overlap"
            )

        if retained_rows <= 0:
            raise RuntimeError("Empty training dataset")

        runtime = time.perf_counter() - start

        manifest = {
            "experiment": 38,
            "seed": SEED,
            "source_dir": str(SOURCE),
            "destination_dir": str(DEST),
            "source_train_rows": source_rows,
            "v2_train_rows": retained_rows,
            "source_validation_rows": val_rows,
            "v2_validation_rows": checked_val_rows,
            "removed_by_reason": dict(reasons),
            "manual_reviews": len(decisions),
            "manual_drops": len(manual_drops),
            "retained_supervised_tokens": (
                kept_supervised_tokens
            ),
            "train_val_shared_prompt_count": 0,
            "test_used_for_filtering": False,
            "validation_preserved": True,
            "full_training_ready": True,
            "runtime_seconds": runtime,
        }

        with open(MANIFEST, "x", encoding="utf-8") as f:
            json.dump(
                manifest,
                f,
                ensure_ascii=False,
                indent=2,
            )

    except Exception:
        # Avoid leaving a misleading, partial V2 dataset.
        shutil.rmtree(DEST)
        raise

    print("=" * 72)
    print("38 - V2 DATASET BUILD SUMMARY")
    print("=" * 72)
    print("Source train:", source_rows)
    print("V2 train:", retained_rows)
    print("Validation:", checked_val_rows)
    print("Removed:", dict(reasons))
    print("Supervised tokens:", kept_supervised_tokens)
    print("Runtime:", round(runtime, 2), "s")
    print("Manifest:", MANIFEST)
    print("V2 DATASET STATUS: READY FOR TRAINING")


def main():
    parser = argparse.ArgumentParser()

    mode = parser.add_mutually_exclusive_group(
        required=True
    )
    mode.add_argument(
        "--prepare",
        action="store_true",
    )
    mode.add_argument(
        "--build",
        action="store_true",
    )

    args = parser.parse_args()

    if args.prepare:
        prepare()
    elif args.build:
        build()


if __name__ == "__main__":
    main()
