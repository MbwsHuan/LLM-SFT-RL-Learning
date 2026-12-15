"""
11.6 - Learning Rate Comparison
Compare 2e-5 / 1e-5 / 5e-6 under identical data and seeds.
"""

import gc
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


ROOT = Path("~/Levi").expanduser()
MODEL = ROOT / "models/Qwen2.5-0.5B-Instruct"
DATA = ROOT / "datasets/align_anything_zh/processed/filtered"
REPORT = ROOT / "trl/runs/day8_lr_comparison.json"

SEED = 42
LRS = [2e-5, 1e-5, 5e-6]
STEPS = 50
ACCUMULATION = 8
VAL_COUNT = 100
EVAL_STEPS = [0, 10, 25, 50]


def load_selected(path, indices):
    wanted = set(indices)
    result = {}

    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in wanted:
                item = json.loads(line)
                ids = item["input_ids"]
                labels = item["labels"]
                mask = item["attention_mask"]

                assert len(ids) == len(labels) == len(mask)
                assert 2 <= len(ids) <= 1024

                tokens = sum(x != -100 for x in labels[1:])
                assert tokens > 0

                result[i] = {
                    "ids": ids,
                    "labels": labels,
                    "mask": mask,
                    "tokens": tokens
                }

                if len(result) == len(wanted):
                    break

    if len(result) != len(wanted):
        raise RuntimeError("Missing selected samples")

    return result


def as_batch(sample, device):
    return {
        "input_ids": torch.tensor(
            [sample["ids"]], device=device
        ),
        "attention_mask": torch.tensor(
            [sample["mask"]], device=device
        ),
        "labels": torch.tensor(
            [sample["labels"]], device=device
        )
    }


@torch.no_grad()
def evaluate(model, samples, order, device):
    model.eval()
    loss_sum = 0.0
    token_sum = 0

    for index in order:
        sample = samples[index]
        batch = as_batch(sample, device)

        loss = model(**batch, use_cache=False).loss
        if not torch.isfinite(loss).item():
            raise RuntimeError("Invalid validation loss")

        loss_sum += loss.item() * sample["tokens"]
        token_sum += sample["tokens"]

    mean_loss = loss_sum / token_sum
    model.train()

    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "tokens": token_sum
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    if REPORT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing report: {REPORT}"
        )

    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(0))

    train_path = DATA / "train_filtered.jsonl"
    val_path = DATA / "validation_filtered.jsonl"

    # Fixed training sample order for all learning rates.
    generator = torch.Generator().manual_seed(SEED)
    train_indices = torch.randperm(
        100939, generator=generator
    )[:STEPS * ACCUMULATION].tolist()

    # Fixed validation subset.
    val_indices = random.Random(SEED).sample(
        range(2059), VAL_COUNT
    )

    print("Loading selected training samples...")
    train_samples = load_selected(train_path, train_indices)

    print("Loading selected validation samples...")
    val_samples = load_selected(val_path, val_indices)

    results = {}

    for lr in LRS:
        print("\n" + "=" * 65)
        print(f"Learning Rate = {lr:.1e}")
        print("=" * 65)

        random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL),
            dtype=torch.float32,
            low_cpu_mem_usage=True
        ).to(device)

        model.config.use_cache = False
        model.train()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=0.01,
            foreach=False
        )

        records = []
        validations = {}

        validations["0"] = evaluate(
            model, val_samples, val_indices, device
        )

        print(
            "Step 0 Validation Loss:",
            validations["0"]["loss"]
        )

        for step in range(1, STEPS + 1):
            indices = train_indices[
                (step - 1) * ACCUMULATION:
                step * ACCUMULATION
            ]

            group_tokens = sum(
                train_samples[i]["tokens"]
                for i in indices
            )

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for index in indices:
                sample = train_samples[index]
                batch = as_batch(sample, device)

                output = model(**batch, use_cache=False)
                loss = output.loss

                if not torch.isfinite(loss).item():
                    raise RuntimeError("Invalid training loss")

                weight = sample["tokens"] / group_tokens
                (loss * weight).backward()

                step_loss += loss.item() * weight
                del output, loss, batch

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=True
            )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            records.append({
                "step": step,
                "loss": step_loss,
                "grad_norm": grad_norm.item(),
                "supervised_tokens": group_tokens
            })

            if step in EVAL_STEPS:
                val_result = evaluate(
                    model, val_samples, val_indices, device
                )
                validations[str(step)] = val_result

                print(
                    f"Step {step:2d} | "
                    f"Train Loss={step_loss:.4f} | "
                    f"Val Loss={val_result['loss']:.6f} | "
                    f"PPL={val_result['perplexity']:.4f}"
                )

        results[str(lr)] = {
            "lr": lr,
            "training": records,
            "validation": validations
        }

        del optimizer, model
        gc.collect()
        torch.cuda.empty_cache()

    print("\n" + "=" * 65)
    print("FINAL LEARNING RATE COMPARISON")
    print("=" * 65)

    for lr in LRS:
        result = results[str(lr)]["validation"]
        print(f"\nLR={lr:.1e}")
        for step in EVAL_STEPS:
            value = result[str(step)]
            print(
                f"Step {step:2d}: "
                f"ValLoss={value['loss']:.6f}, "
                f"PPL={value['perplexity']:.4f}"
            )

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT, "w", encoding="utf-8") as f:
        json.dump({
            "stage": "11.6",
            "seed": SEED,
            "train_indices": train_indices,
            "validation_indices": val_indices,
            "learning_rates": LRS,
            "results": results
        }, f, ensure_ascii=False, indent=2)

    print("\nReport saved:", REPORT)
    print("11.6 Experiment Completed!")


if __name__ == "__main__":
    main()
