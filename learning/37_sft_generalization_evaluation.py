
"""
37 - SFT Generalization Evaluation

Compare frozen Base and SFT models on:
    full validation: 2059 samples
    held-out test:   1040 samples

Metrics:
    answer-only token-weighted CE
    perplexity
    supervised token top-1 accuracy
    elapsed time
    samples/s and tokens/s
    peak GPU memory

CPU checkpoint load + one P100 GPU.
No training and no parameter updates.
"""

import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM


ROOT = Path.home() / "Levi"

BASE_PATH = ROOT / "models/Qwen2.5-0.5B-Instruct"
BEST_PATH = ROOT / "checkpoints/sft/full_training/best_model.pt"

DATA_DIR = (
    ROOT / "datasets/align_anything_zh/processed/filtered"
)

DATASETS = {
    "validation": DATA_DIR / "validation_filtered.jsonl",
    "test": DATA_DIR / "test_filtered.jsonl",
}

EXPECTED_ROWS = {
    "validation": 2059,
    "test": 1040,
}

OUT_DIR = ROOT / "trl/runs/sft_generalization_evaluation"
REPORT_PATH = OUT_DIR / "evaluation_report.json"
SUMMARY_PATH = OUT_DIR / "evaluation_summary.txt"

DEVICE = torch.device("cuda:0")
DTYPE = torch.float32


def load_model(sft=False):
    start = time.perf_counter()

    model = AutoModelForCausalLM.from_pretrained(
        str(BASE_PATH),
        dtype=DTYPE,
        low_cpu_mem_usage=True,
    )

    if sft:
        print("Loading SFT weights...", flush=True)

        state = torch.load(
            BEST_PATH,
            map_location="cpu",
            weights_only=True,
        )

        model.load_state_dict(state, strict=True)
        del state
        gc.collect()

    model = model.to(DEVICE)
    model.eval()
    model.config.use_cache = False

    torch.cuda.synchronize()

    return model, time.perf_counter() - start


@torch.inference_mode()
def evaluate_split(model, split, path):
    if not path.is_file():
        raise FileNotFoundError(path)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    torch.cuda.synchronize()

    total_nll = 0.0
    supervised_tokens = 0
    input_tokens = 0
    correct_tokens = 0
    rows = 0

    start = time.perf_counter()

    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError(
                    f"Blank line: {split}:{line_no}"
                )

            sample = json.loads(line)

            ids = sample["input_ids"]
            labels = sample["labels"]
            mask = sample["attention_mask"]

            if not (
                len(ids) == len(labels) == len(mask)
                and len(ids) >= 2
            ):
                raise ValueError(
                    f"Invalid lengths: {split}:{line_no}"
                )

            if any(
                y != -100 and y != x
                for x, y in zip(ids, labels)
            ):
                raise ValueError(
                    f"Invalid label alignment: "
                    f"{split}:{line_no}"
                )

            input_ids = torch.tensor(
                [ids],
                dtype=torch.long,
                device=DEVICE,
            )

            attention_mask = torch.tensor(
                [mask],
                dtype=torch.long,
                device=DEVICE,
            )

            target = torch.tensor(
                labels[1:],
                dtype=torch.long,
                device=DEVICE,
            )

            valid = target != -100
            count = int(valid.sum().item())

            if count == 0:
                raise ValueError(
                    f"No supervised tokens: "
                    f"{split}:{line_no}"
                )

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )

            # Causal shift: logits at t predict token t+1.
            logits = outputs.logits[0, :-1, :].float()

            nll = F.cross_entropy(
                logits,
                target,
                ignore_index=-100,
                reduction="sum",
            )

            predictions = logits.argmax(dim=-1)

            correct = (
                (predictions == target) & valid
            ).sum()

            total_nll += float(nll.item())
            correct_tokens += int(correct.item())
            supervised_tokens += count
            input_tokens += len(ids)
            rows += 1

            del (
                input_ids,
                attention_mask,
                target,
                valid,
                outputs,
                logits,
                predictions,
                nll,
                correct,
            )

            if rows % 200 == 0:
                print(
                    f"[{split}] {rows:,} samples",
                    flush=True,
                )

    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    if rows != EXPECTED_ROWS[split]:
        raise RuntimeError(
            f"{split}: expected {EXPECTED_ROWS[split]}, "
            f"got {rows}"
        )

    loss = total_nll / supervised_tokens
    ppl = math.exp(loss)
    accuracy = correct_tokens / supervised_tokens

    return {
        "split": split,
        "samples": rows,
        "input_tokens": input_tokens,
        "supervised_tokens": supervised_tokens,
        "nll_sum": total_nll,
        "loss": loss,
        "perplexity": ppl,
        "token_accuracy": accuracy,
        "evaluation_seconds": seconds,
        "samples_per_second": rows / seconds,
        "input_tokens_per_second": input_tokens / seconds,
        "supervised_tokens_per_second": (
            supervised_tokens / seconds
        ),
        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated(DEVICE)
            / 1024**3
        ),
    }


def run_model(name, sft=False):
    print("\n" + "=" * 75)
    print("MODEL:", name)
    print("=" * 75)

    model, load_seconds = load_model(sft=sft)

    results = {}
    for split, path in DATASETS.items():
        print(f"\nEvaluating {split}...", flush=True)

        result = evaluate_split(model, split, path)
        results[split] = result

        print(
            f"{split}: "
            f"Loss={result['loss']:.6f}, "
            f"PPL={result['perplexity']:.6f}, "
            f"Accuracy={result['token_accuracy']:.4%}, "
            f"Time={result['evaluation_seconds']:.2f}s",
            flush=True,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": name,
        "load_seconds": load_seconds,
        "splits": results,
        "total_model_seconds": (
            load_seconds
            + sum(
                r["evaluation_seconds"]
                for r in results.values()
            )
        ),
    }


def main():
    start = time.perf_counter()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    if not BEST_PATH.is_file():
        raise FileNotFoundError(BEST_PATH)

    if REPORT_PATH.exists() or SUMMARY_PATH.exists():
        raise FileExistsError(
            "37 report already exists; refusing overwrite"
        )

    print("=" * 75)
    print("37 - SFT GENERALIZATION EVALUATION")
    print("=" * 75)
    print("GPU:", torch.cuda.get_device_name(DEVICE))
    print("Precision: FP32")
    print("Evaluation: answer-only token-weighted CE")
    print("No optimizer, no gradient updates")

    base = run_model("base", sft=False)
    sft = run_model("sft", sft=True)

    comparisons = {}

    for split in DATASETS:
        a = base["splits"][split]
        b = sft["splits"][split]

        comparisons[split] = {
            "base_loss": a["loss"],
            "sft_loss": b["loss"],
            "absolute_loss_change": b["loss"] - a["loss"],
            "relative_loss_reduction_percent": (
                (a["loss"] - b["loss"])
                / a["loss"] * 100
            ),
            "base_ppl": a["perplexity"],
            "sft_ppl": b["perplexity"],
            "base_token_accuracy": a["token_accuracy"],
            "sft_token_accuracy": b["token_accuracy"],
        }

    total_runtime = time.perf_counter() - start

    report = {
        "experiment": 37,
        "checkpoint": str(BEST_PATH),
        "model_dtype": str(DTYPE),
        "evaluation_method": "answer_only_token_weighted",
        "base": base,
        "sft": sft,
        "comparisons": comparisons,
        "total_runtime_seconds": total_runtime,
    }

    lines = [
        "=" * 76,
        "37 - GENERALIZATION EVALUATION SUMMARY",
        "=" * 76,
        "",
    ]

    for split in DATASETS:
        x = comparisons[split]

        lines.extend([
            f"[{split.upper()}]",
            f"Base Loss: {x['base_loss']:.6f}",
            f"SFT Loss: {x['sft_loss']:.6f}",
            f"Relative Loss Reduction: "
            f"{x['relative_loss_reduction_percent']:.4f}%",
            f"Base PPL: {x['base_ppl']:.6f}",
            f"SFT PPL: {x['sft_ppl']:.6f}",
            f"Base Token Accuracy: "
            f"{x['base_token_accuracy']:.4%}",
            f"SFT Token Accuracy: "
            f"{x['sft_token_accuracy']:.4%}",
            "",
        ])

    for obj in (base, sft):
        lines.extend([
            f"[{obj['model'].upper()} RUNTIME]",
            f"Model loading: {obj['load_seconds']:.2f}s",
        ])

        for split, r in obj["splits"].items():
            lines.extend([
                f"{split} evaluation: "
                f"{r['evaluation_seconds']:.2f}s",
                f"{split} samples/s: "
                f"{r['samples_per_second']:.2f}",
                f"{split} supervised tokens/s: "
                f"{r['supervised_tokens_per_second']:.2f}",
                f"{split} peak GPU: "
                f"{r['peak_allocated_gib']:.3f} GiB",
            ])

        lines.append("")

    lines.extend([
        f"Total runtime: {total_runtime:.2f}s",
        "Status: SUCCESS",
    ])

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "x", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2,
        )

    with open(SUMMARY_PATH, "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    print("JSON report:", REPORT_PATH)
    print("Summary:", SUMMARY_PATH)


if __name__ == "__main__":
    main()
