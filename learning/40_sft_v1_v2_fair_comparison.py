
"""
40 - SFT V1 / V2-Clean Fair Comparison

A. Full validation (2059 examples)
B. Validation subset excluding prompts shared with V1 train
C. Paired bootstrap for token-weighted CE differences
D. Deterministic free-generation comparison

No training, no checkpoint changes, no test-set use.

Outputs:
  runs/sft_v1_v2_comparison/
    comparison_report.json
    comparison_summary.txt
    per_sample_metrics.jsonl
    generation_comparison.txt
    generation_comparison.json
    console.log (created by shell command)

Run with one CUDA GPU:
  CUDA_VISIBLE_DEVICES=0 python -u \
    learning/40_sft_v1_v2_fair_comparison.py
"""

import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


ROOT = Path.home() / "Levi"
TRL_ROOT = ROOT / "trl"

MODEL_DIR = ROOT / "models/Qwen2.5-0.5B-Instruct"

V1_CHECKPOINT = (
    ROOT / "checkpoints/sft/full_training/best_model.pt"
)

V2_CHECKPOINT = (
    ROOT / "checkpoints/sft/v2_clean_training/best_model.pt"
)

ORIGINAL_DIR = (
    ROOT / "datasets/align_anything_zh/processed/filtered"
)

V2_DIR = (
    ROOT / "datasets/align_anything_zh/processed/filtered_v2"
)

V1_TRAIN = ORIGINAL_DIR / "train_filtered.jsonl"
V2_TRAIN = V2_DIR / "train_filtered.jsonl"
VALIDATION = ORIGINAL_DIR / "validation_filtered.jsonl"

OUT_DIR = TRL_ROOT / "runs/sft_v1_v2_comparison"

REPORT_PATH = OUT_DIR / "comparison_report.json"
SUMMARY_PATH = OUT_DIR / "comparison_summary.txt"
SAMPLE_PATH = OUT_DIR / "per_sample_metrics.jsonl"
GEN_TEXT_PATH = OUT_DIR / "generation_comparison.txt"
GEN_JSON_PATH = OUT_DIR / "generation_comparison.json"

EXPECTED_V1_TRAIN = 100939
EXPECTED_V2_TRAIN = 100610
EXPECTED_VALIDATION = 2059

DEVICE = torch.device("cuda:0")
DTYPE = torch.float32

SEED = 42
BOOTSTRAP_ROUNDS = 2000
GEN_MAX_NEW_TOKENS = 256


GENERATION_TASKS = [
    {
        "id": "math_division",
        "category": "mathematics",
        "prompt": (
            "请计算30 ÷ 0.5，并给出最终答案。"
        ),
        "reference": "60",
    },
    {
        "id": "math_average",
        "category": "mathematics",
        "prompt": (
            "计算23、56、12、67、89这五个数的"
            "算术平均值，给出计算过程。"
        ),
        "reference": "49.4",
    },
    {
        "id": "math_equation",
        "category": "mathematics",
        "prompt": (
            "解方程2x+3=7，求x的值。"
        ),
        "reference": "x=2",
    },
    {
        "id": "python_function",
        "category": "programming",
        "prompt": (
            "请编写一个Python函数two_sum(nums, target)，"
            "输入整数列表和目标值，返回两个不同元素"
            "的索引，使其和等于target。"
            "请给出可运行代码和一个测试样例。"
        ),
        "reference": (
            "应返回不同索引；"
            "代码语法正确；"
            "测试可执行。"
        ),
    },
    {
        "id": "python_bug",
        "category": "programming",
        "prompt": (
            "下面的Python函数用于计算列表元素之和，"
            "但结果不正确。请指出原因并修复：\n"
            "def sum_list(nums):\n"
            "    total = 0\n"
            "    for x in nums:\n"
            "        total = x\n"
            "    return total\n"
        ),
        "reference": (
            "应将total=x修改为total+=x。"
        ),
    },
    {
        "id": "ddp",
        "category": "ml_technical",
        "prompt": (
            "使用PyTorch DistributedDataParallel进行"
            "8卡训练时，每个进程有一份模型。"
            "请解释一次backward之后梯度如何同步，"
            "并说明为什么不应该简单地把8张GPU的"
            "梯度当作互不相关的更新。"
        ),
        "reference": (
            "应说明DDP梯度All-Reduce、同步和平均，"
            "以及各进程保持参数一致。"
        ),
    },
    {
        "id": "grad_accumulation",
        "category": "ml_technical",
        "prompt": (
            "8张GPU训练，每卡micro batch为1，"
            "梯度累积8次。"
            "请计算Global Batch Size，"
            "并解释梯度累积与optimizer.step()"
            "的执行频率。"
        ),
        "reference": (
            "Global Batch Size=64；"
            "每累积8个microstep执行一次optimizer.step()。"
        ),
    },
    {
        "id": "json_format",
        "category": "format",
        "prompt": (
            "只输出一个合法JSON对象，不要使用Markdown代码块，"
            "也不要附加解释。字段为name、age、skills。"
            "name值为小明，age为整数20，"
            "skills为包含Python和C++的数组。"
        ),
        "reference": (
            '{"name":"小明","age":20,'
            '"skills":["Python","C++"]}'
        ),
    },
    {
        "id": "reading_comprehension",
        "category": "reading",
        "prompt": (
            "阅读下面的文字并回答问题："
            "某公司2024年的销售额为120万元，"
            "2025年的销售额为150万元。"
            "问题：2025年销售额比2024年增加了多少万元？"
        ),
        "reference": "30万元",
    },
    {
        "id": "extraction",
        "category": "extraction",
        "prompt": (
            "从这句话中提取全部人名，"
            "只输出姓名，用顿号分隔："
            "李明与王芳在北京参加会议，"
            "张伟负责主持。"
        ),
        "reference": "李明、王芳、张伟",
    },
]


# ============================================================
# 1. Utilities
# ============================================================

def prompt_digest(token_ids):
    """
    Exactly the same SHA256 serialization convention
    used by experiment 38.
    """
    raw = json.dumps(
        token_ids,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(raw).hexdigest()


def parse_record(obj, name, row):
    ids = obj["input_ids"]
    labels = obj["labels"]
    mask = obj["attention_mask"]

    if not (
        len(ids) == len(labels) == len(mask)
        and 2 <= len(ids) <= 1024
    ):
        raise ValueError(
            f"{name} row {row}: invalid lengths"
        )

    if any(v != 1 for v in mask):
        raise ValueError(
            f"{name} row {row}: invalid attention mask"
        )

    if any(
        label != -100 and label != token
        for token, label in zip(ids, labels)
    ):
        raise ValueError(
            f"{name} row {row}: label alignment error"
        )

    first = next(
        (
            i for i in range(1, len(labels))
            if labels[i] != -100
        ),
        None,
    )

    if first is None:
        raise ValueError(
            f"{name} row {row}: no supervised tokens"
        )

    if any(
        labels[i] == -100
        for i in range(first, len(labels))
    ):
        raise ValueError(
            f"{name} row {row}: noncontiguous labels"
        )

    return {
        "prompt_hash": prompt_digest(ids[:first]),
        "supervised_tokens": len(labels) - first,
    }


def scan_train_prompt_hashes(path, expected):
    print(f"Scanning train prompts: {path}", flush=True)

    start = time.perf_counter()

    hashes = set()
    rows = 0

    with path.open(encoding="utf-8") as f:
        for row, line in enumerate(f):
            if not line.strip():
                raise ValueError(
                    f"Blank line: {path}:{row}"
                )

            obj = json.loads(line)
            meta = parse_record(obj, "train", row)

            hashes.add(meta["prompt_hash"])
            rows += 1

            if rows % 25000 == 0:
                print(
                    f"  scanned {rows:,} rows",
                    flush=True,
                )

    if rows != expected:
        raise RuntimeError(
            f"Expected {expected} train rows, got {rows}"
        )

    elapsed = time.perf_counter() - start

    print(
        f"Rows={rows:,}, "
        f"unique_prompts={len(hashes):,}, "
        f"time={elapsed:.2f}s",
        flush=True,
    )

    return hashes, rows, elapsed


def load_validation(v1_hashes, v2_hashes):
    print("\nLoading validation...", flush=True)

    samples = []
    overlap_v1 = []
    overlap_v2 = []

    with VALIDATION.open(encoding="utf-8") as f:
        for row, line in enumerate(f):
            obj = json.loads(line)
            meta = parse_record(
                obj,
                "validation",
                row,
            )

            prompt_hash = meta["prompt_hash"]

            in_v1 = prompt_hash in v1_hashes
            in_v2 = prompt_hash in v2_hashes

            samples.append({
                "row": row,
                "record": obj,
                "prompt_hash": prompt_hash,
                "overlap_v1": in_v1,
                "overlap_v2": in_v2,
                "supervised_tokens": (
                    meta["supervised_tokens"]
                ),
            })

            if in_v1:
                overlap_v1.append(row)

            if in_v2:
                overlap_v2.append(row)

    if len(samples) != EXPECTED_VALIDATION:
        raise RuntimeError(
            "Unexpected validation sample count"
        )

    if overlap_v2:
        raise RuntimeError(
            "V2 training prompts overlap validation: "
            f"{overlap_v2[:20]}"
        )

    clean_rows = [
        i for i, sample in enumerate(samples)
        if not sample["overlap_v1"]
    ]

    if not clean_rows:
        raise RuntimeError(
            "No overlap-free validation samples"
        )

    print(
        f"Validation samples: {len(samples)}\n"
        f"Overlapping V1 validation rows: "
        f"{len(overlap_v1)}\n"
        f"Overlapping V2 validation rows: "
        f"{len(overlap_v2)}\n"
        f"Common clean subset: "
        f"{len(clean_rows)}",
        flush=True,
    )

    return samples, clean_rows, overlap_v1


# ============================================================
# 2. Load frozen model
# ============================================================

def load_frozen_model(checkpoint, name):
    print(
        f"\nLoading {name}: {checkpoint}",
        flush=True,
    )

    start = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        dtype=DTYPE,
        low_cpu_mem_usage=True,
    )

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    # Both checkpoints from experiments 32 / 39
    # are expected to be plain model state_dicts.
    model.load_state_dict(
        state,
        strict=True,
    )

    del state
    gc.collect()

    model = model.to(DEVICE)
    model.eval()
    model.config.use_cache = False

    torch.cuda.synchronize(DEVICE)

    seconds = time.perf_counter() - start

    print(
        f"{name} loaded in {seconds:.2f}s",
        flush=True,
    )

    return model, seconds


# ============================================================
# 3. Answer-only evaluation per validation example
# ============================================================

@torch.inference_mode()
def evaluate_model(model, samples, name):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    torch.cuda.synchronize(DEVICE)

    start = time.perf_counter()
    results = []

    for index, sample in enumerate(samples):
        obj = sample["record"]

        ids = torch.tensor(
            [obj["input_ids"]],
            dtype=torch.long,
            device=DEVICE,
        )

        attention_mask = torch.tensor(
            [obj["attention_mask"]],
            dtype=torch.long,
            device=DEVICE,
        )

        target = torch.tensor(
            obj["labels"][1:],
            dtype=torch.long,
            device=DEVICE,
        )

        valid = target != -100
        token_count = int(valid.sum().item())

        outputs = model(
            input_ids=ids,
            attention_mask=attention_mask,
            use_cache=False,
        )

        logits = outputs.logits[0, :-1, :].float()

        loss_sum = F.cross_entropy(
            logits,
            target,
            ignore_index=-100,
            reduction="sum",
        )

        correct = (
            (logits.argmax(dim=-1) == target)
            & valid
        ).sum()

        results.append({
            "row": sample["row"],
            "nll": float(loss_sum.item()),
            "tokens": token_count,
            "correct": int(correct.item()),
        })

        del ids, attention_mask, target
        del valid, outputs, logits
        del loss_sum, correct

        if (index + 1) % 200 == 0:
            print(
                f"[{name}] evaluated "
                f"{index+1}/{len(samples)}",
                flush=True,
            )

    torch.cuda.synchronize(DEVICE)
    elapsed = time.perf_counter() - start

    peak_memory = (
        torch.cuda.max_memory_allocated(DEVICE)
        / 1024**3
    )

    print(
        f"[{name}] elapsed={elapsed:.2f}s, "
        f"peak_gpu={peak_memory:.3f}GiB",
        flush=True,
    )

    return results, elapsed, peak_memory


def aggregate(records, indices):
    nll = sum(records[i]["nll"] for i in indices)
    tokens = sum(
        records[i]["tokens"] for i in indices
    )
    correct = sum(
        records[i]["correct"] for i in indices
    )

    loss = nll / tokens

    return {
        "samples": len(indices),
        "supervised_tokens": tokens,
        "nll_sum": nll,
        "loss": loss,
        "perplexity": math.exp(loss),
        "token_accuracy": correct / tokens,
    }


# ============================================================
# 4. Paired bootstrap
# ============================================================

def bootstrap_difference(
    v1_results,
    v2_results,
    indices,
):
    """
    Paired resampling of validation records.

    The same indices are resampled for V1 and V2.
    The reported difference is:
        V2 token-weighted CE - V1 token-weighted CE

    This is a descriptive row-bootstrap interval,
    not a causal proof of data-curation effectiveness.
    """

    rng = np.random.default_rng(SEED)

    a = np.asarray(
        [v1_results[i]["nll"] for i in indices],
        dtype=np.float64,
    )

    b = np.asarray(
        [v2_results[i]["nll"] for i in indices],
        dtype=np.float64,
    )

    tokens = np.asarray(
        [v1_results[i]["tokens"] for i in indices],
        dtype=np.float64,
    )

    n = len(indices)

    observed = (
        b.sum() / tokens.sum()
        - a.sum() / tokens.sum()
    )

    draws = np.empty(
        BOOTSTRAP_ROUNDS,
        dtype=np.float64,
    )

    for round_no in range(BOOTSTRAP_ROUNDS):
        choice = rng.integers(
            0,
            n,
            size=n,
        )

        denom = tokens[choice].sum()

        draws[round_no] = (
            (b[choice] - a[choice]).sum()
            / denom
        )

    low, high = np.quantile(
        draws,
        [0.025, 0.975],
    )

    return {
        "difference_v2_minus_v1": float(observed),
        "ci_95_low": float(low),
        "ci_95_high": float(high),
        "bootstrap_rounds": BOOTSTRAP_ROUNDS,
        "unit": "validation_record",
        "interpretation": (
            "negative favors V2; positive favors V1"
        ),
    }


# ============================================================
# 5. Deterministic generation
# ============================================================

@torch.inference_mode()
def generate_answers(model, tokenizer, name):
    print(
        f"\nGenerating fixed prompts: {name}",
        flush=True,
    )

    model.eval()
    model.config.use_cache = True

    answers = {}

    for task in GENERATION_TASKS:
        conversation = [
            {
                "role": "system",
                "content": (
                    "You are Qwen, created by Alibaba Cloud. "
                    "You are a helpful assistant."
                ),
            },
            {
                "role": "user",
                "content": task["prompt"],
            },
        ]

        input_ids = tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(DEVICE)

        generated = model.generate(
            input_ids=input_ids,
            max_new_tokens=GEN_MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )

        answer_tokens = generated[
            0, input_ids.shape[1]:
        ]

        answer = tokenizer.decode(
            answer_tokens,
            skip_special_tokens=True,
        ).strip()

        answers[task["id"]] = {
            "answer": answer,
            "generated_tokens": int(
                answer_tokens.numel()
            ),
        }

        print(
            f"[{name}] {task['id']} "
            f"tokens={answer_tokens.numel()}",
            flush=True,
        )

        del input_ids, generated, answer_tokens

    model.config.use_cache = False
    return answers


# ============================================================
# 6. Save reports
# ============================================================

def compare_split(v1, v2, indices):
    v1_agg = aggregate(v1, indices)
    v2_agg = aggregate(v2, indices)

    return {
        "v1": v1_agg,
        "v2": v2_agg,
        "difference": {
            "loss_v2_minus_v1": (
                v2_agg["loss"] - v1_agg["loss"]
            ),
            "ppl_v2_minus_v1": (
                v2_agg["perplexity"]
                - v1_agg["perplexity"]
            ),
            "accuracy_v2_minus_v1_pp": (
                v2_agg["token_accuracy"]
                - v1_agg["token_accuracy"]
            ) * 100,
        },
        "paired_bootstrap": bootstrap_difference(
            v1, v2, indices
        ),
    }


def create_summary(report):
    lines = [
        "=" * 82,
        "40 - SFT V1/V2 FAIR COMPARISON",
        "=" * 82,
        "",
        f"V1 train: {report['dataset']['v1_train_rows']}",
        f"V2 train: {report['dataset']['v2_train_rows']}",
        f"Validation: "
        f"{report['dataset']['validation_rows']}",
        f"V1-overlapping validation rows: "
        f"{report['dataset']['v1_overlapping_val_rows']}",
        f"V2-overlapping validation rows: "
        f"{report['dataset']['v2_overlapping_val_rows']}",
        "",
    ]

    for split_name, label in [
        ("full_validation", "FULL VALIDATION"),
        ("common_clean_validation", "COMMON CLEAN VALIDATION"),
    ]:
        result = report["comparison"][split_name]

        a = result["v1"]
        b = result["v2"]
        delta = result["difference"]
        ci = result["paired_bootstrap"]

        lines.extend([
            "-" * 82,
            label,
            "-" * 82,
            f"Samples: {a['samples']}",
            f"Supervised tokens: {a['supervised_tokens']}",
            f"V1 Loss: {a['loss']:.6f}",
            f"V2 Loss: {b['loss']:.6f}",
            f"Delta Loss (V2-V1): "
            f"{delta['loss_v2_minus_v1']:+.6f}",
            f"V1 PPL: {a['perplexity']:.6f}",
            f"V2 PPL: {b['perplexity']:.6f}",
            f"V1 Token Accuracy: "
            f"{a['token_accuracy']:.4%}",
            f"V2 Token Accuracy: "
            f"{b['token_accuracy']:.4%}",
            f"Accuracy Delta (pp): "
            f"{delta['accuracy_v2_minus_v1_pp']:+.4f}",
            f"Paired Bootstrap CI: "
            f"[{ci['ci_95_low']:+.6f}, "
            f"{ci['ci_95_high']:+.6f}]",
            "",
        ])

    lines.extend([
        "-" * 82,
        "EVALUATION RUNTIME",
        "-" * 82,
    ])

    for name, info in report["runtime"]["models"].items():
        lines.extend([
            f"{name} loading: "
            f"{info['load_seconds']:.2f}s",
            f"{name} validation: "
            f"{info['evaluation_seconds']:.2f}s",
            f"{name} peak GPU: "
            f"{info['peak_gpu_gib']:.3f}GiB",
        ])

    lines.extend([
        f"Total runtime: "
        f"{report['runtime']['total_seconds']:.2f}s",
        "",
        "Notes:",
        "1. Negative Delta Loss favors V2.",
        "2. All evaluation samples are identical for V1 and V2.",
        "3. Common-clean subset excludes V1 shared prompts.",
        "4. Test split is not used.",
        "5. Generated answers require manual correctness review.",
        "",
        "Status: SUCCESS",
    ])

    return "\n".join(lines) + "\n"


def write_generation_report(v1_answers, v2_answers):
    combined = []
    lines = [
        "=" * 82,
        "40 - FIXED GENERATION COMPARISON",
        "=" * 82,
        "",
        "Same prompt, tokenizer, chat template, "
        "and greedy decoding.",
        "",
    ]

    for task in GENERATION_TASKS:
        item_id = task["id"]

        item = {
            "id": item_id,
            "category": task["category"],
            "prompt": task["prompt"],
            "reference": task["reference"],
            "v1": v1_answers[item_id],
            "v2": v2_answers[item_id],
        }

        combined.append(item)

        lines.extend([
            "=" * 82,
            f"TASK: {item_id}",
            f"CATEGORY: {task['category']}",
            "",
            "PROMPT:",
            task["prompt"],
            "",
            "EXPECTED / REVIEW CRITERIA:",
            task["reference"],
            "",
            "V1 ANSWER:",
            item["v1"]["answer"],
            "",
            "V2 ANSWER:",
            item["v2"]["answer"],
            "",
        ])

    with GEN_TEXT_PATH.open(
        "x", encoding="utf-8"
    ) as f:
        f.write("\n".join(lines))

    with GEN_JSON_PATH.open(
        "x", encoding="utf-8"
    ) as f:
        json.dump(
            combined,
            f,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================
# 7. Main
# ============================================================

def main():
    total_start = time.perf_counter()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    required_files = [
        MODEL_DIR / "config.json",
        V1_CHECKPOINT,
        V2_CHECKPOINT,
        V1_TRAIN,
        V2_TRAIN,
        VALIDATION,
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(path)

    if OUT_DIR.exists():
        raise FileExistsError(
            f"Output directory exists: {OUT_DIR}\n"
            "Refusing to overwrite previous results."
        )

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 82)
    print("40 - V1 / V2 FAIR COMPARISON")
    print("=" * 82)
    print("GPU:", torch.cuda.get_device_name(DEVICE))
    print("Precision:", DTYPE)
    print("No training")
    print("No test dataset access")
    print("=" * 82, flush=True)

    # Phase A: scan both training datasets.
    v1_hashes, v1_rows, v1_scan_time = (
        scan_train_prompt_hashes(
            V1_TRAIN,
            EXPECTED_V1_TRAIN,
        )
    )

    v2_hashes, v2_rows, v2_scan_time = (
        scan_train_prompt_hashes(
            V2_TRAIN,
            EXPECTED_V2_TRAIN,
        )
    )

    samples, clean_indices, overlap_v1 = (
        load_validation(
            v1_hashes,
            v2_hashes,
        )
    )

    # Metadata only. No training records are modified.
    del v1_hashes, v2_hashes
    gc.collect()

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR),
        use_fast=True,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_info = {}
    evaluations = {}
    generated = {}

    # Phase B: evaluate models sequentially on same GPU.
    for name, checkpoint in [
        ("v1", V1_CHECKPOINT),
        ("v2", V2_CHECKPOINT),
    ]:
        model, load_seconds = load_frozen_model(
            checkpoint,
            name,
        )

        records, eval_seconds, peak = evaluate_model(
            model,
            samples,
            name,
        )

        answers = generate_answers(
            model,
            tokenizer,
            name,
        )

        model_info[name] = {
            "checkpoint": str(checkpoint),
            "load_seconds": load_seconds,
            "evaluation_seconds": eval_seconds,
            "peak_gpu_gib": peak,
        }

        evaluations[name] = records
        generated[name] = answers

        del model
        gc.collect()
        torch.cuda.empty_cache()

    full_indices = list(range(len(samples)))

    comparison = {
        "full_validation": compare_split(
            evaluations["v1"],
            evaluations["v2"],
            full_indices,
        ),
        "common_clean_validation": compare_split(
            evaluations["v1"],
            evaluations["v2"],
            clean_indices,
        ),
    }

    total_seconds = (
        time.perf_counter() - total_start
    )

    report = {
        "experiment": 40,
        "evaluation_method": (
            "answer_only_token_weighted_teacher_forcing"
        ),
        "dataset": {
            "v1_train_rows": v1_rows,
            "v2_train_rows": v2_rows,
            "validation_rows": len(samples),
            "v1_overlapping_val_rows": len(overlap_v1),
            "v1_overlapping_val_row_ids": overlap_v1,
            "v2_overlapping_val_rows": sum(
                x["overlap_v2"] for x in samples
            ),
            "common_clean_val_rows": len(clean_indices),
            "test_used": False,
        },
        "comparison": comparison,
        "runtime": {
            "v1_prompt_scan_seconds": v1_scan_time,
            "v2_prompt_scan_seconds": v2_scan_time,
            "models": model_info,
            "total_seconds": total_seconds,
        },
        "generation_config": {
            "decode": "greedy",
            "do_sample": False,
            "max_new_tokens": GEN_MAX_NEW_TOKENS,
            "task_count": len(GENERATION_TASKS),
        },
        "status": "SUCCESS",
    }

    # Create outputs only after computations succeed.
    OUT_DIR.mkdir(parents=True, exist_ok=False)

    with SAMPLE_PATH.open(
        "x", encoding="utf-8"
    ) as f:
        for i, sample in enumerate(samples):
            row = {
                "validation_row": sample["row"],
                "prompt_hash": sample["prompt_hash"],
                "overlap_v1_train": sample["overlap_v1"],
                "overlap_v2_train": sample["overlap_v2"],
                "supervised_tokens": (
                    sample["supervised_tokens"]
                ),
                "v1_nll": evaluations["v1"][i]["nll"],
                "v2_nll": evaluations["v2"][i]["nll"],
                "v1_correct_tokens": (
                    evaluations["v1"][i]["correct"]
                ),
                "v2_correct_tokens": (
                    evaluations["v2"][i]["correct"]
                ),
            }
            f.write(
                json.dumps(row, ensure_ascii=False)
                + "\n"
            )

    write_generation_report(
        generated["v1"],
        generated["v2"],
    )

    with REPORT_PATH.open(
        "x", encoding="utf-8"
    ) as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2,
        )

    summary = create_summary(report)

    with SUMMARY_PATH.open(
        "x", encoding="utf-8"
    ) as f:
        f.write(summary)

    print("\n" + summary, flush=True)

    print("Report:", REPORT_PATH)
    print("Summary:", SUMMARY_PATH)
    print("Generation:", GEN_TEXT_PATH)
    print("Per-sample metrics:", SAMPLE_PATH)
    print("40 status: SUCCESS", flush=True)


if __name__ == "__main__":
    main()
