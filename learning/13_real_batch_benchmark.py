import os
import gc
import json
import time
import random

import torch
from transformers import AutoModelForCausalLM


# ============================================================
# 10.3.6 Real Batch Benchmark
# ============================================================

MODEL_PATH = os.path.expanduser(
    "~/Levi/models/Qwen2.5-0.5B-Instruct"
)

DATA_PATH = os.path.expanduser(
    "~/Levi/datasets/align_anything_zh/processed/filtered/train_filtered.jsonl"
)

OUTPUT_PATH = os.path.expanduser(
    "~/Levi/trl/runs/real_batch_benchmark.json"
)

DEVICE = "cuda:0"
DTYPE = torch.float32
LEARNING_RATE = 2e-5
RANDOM_SEED = 42

CONFIGS = [
    (1, 512),
    (1, 1024),
    (2, 512),
    (2, 1024),
]


# ============================================================
# 1. Load Real Samples
# ============================================================

def load_samples():

    print("\n[1] Loading Real Samples")

    candidates = []

    with open(DATA_PATH, encoding="utf-8") as f:

        for line in f:

            item = json.loads(line)

            total_length = len(item["input_ids"])

            supervised = sum(
                x != -100 for x in item["labels"]
            )

            if supervised == 0:
                continue

            if total_length <= 1024:
                candidates.append(item)

    random.seed(RANDOM_SEED)
    random.shuffle(candidates)

    # Choose samples with different lengths.
    selected = []

    for item in candidates:

        length = len(item["input_ids"])

        if not selected:
            selected.append(item)

        elif all(
            abs(length - len(x["input_ids"])) >= 50
            for x in selected
        ):
            selected.append(item)

        if len(selected) == 2:
            break

    if len(selected) < 2:
        raise RuntimeError("Could not find two suitable samples.")

    for i, item in enumerate(selected):

        print(
            f"Sample {i}: "
            f"Total={len(item['input_ids'])}, "
            f"Prompt={item['prompt_length']}, "
            f"Answer={item['answer_length']}, "
            f"Supervised={sum(x != -100 for x in item['labels'])}"
        )

    return selected


# ============================================================
# 2. Build Real Batch
# ============================================================

def build_batch(samples, batch_size, max_length):

    batch_samples = samples[:batch_size]

    rows = []

    for item in batch_samples:

        input_ids = item["input_ids"]
        labels = item["labels"]

        if len(input_ids) != len(labels):
            raise ValueError("Input IDs and Labels mismatch.")

        if len(input_ids) > max_length:
            raise ValueError("Sample exceeds max sequence length.")

        valid_tokens = sum(x != -100 for x in labels)

        if valid_tokens == 0:
            raise ValueError("Sample has no supervised tokens.")

        # Right padding.
        pad_length = max_length - len(input_ids)

        rows.append({
            "input_ids": input_ids + [151643] * pad_length,
            "attention_mask": [1] * len(input_ids) + [0] * pad_length,
            "labels": labels + [-100] * pad_length,
            "real_length": len(input_ids),
            "valid_tokens": valid_tokens,
        })

    batch = {

        "input_ids": torch.tensor(
            [x["input_ids"] for x in rows],
            dtype=torch.long,
            device=DEVICE
        ),

        "attention_mask": torch.tensor(
            [x["attention_mask"] for x in rows],
            dtype=torch.long,
            device=DEVICE
        ),

        "labels": torch.tensor(
            [x["labels"] for x in rows],
            dtype=torch.long,
            device=DEVICE
        )
    }

    return batch, rows


# ============================================================
# 3. Gradient Validation
# ============================================================

def validate_gradients(model):

    has_gradient = False

    for name, param in model.named_parameters():

        if param.grad is None:
            continue

        has_gradient = True

        if not torch.isfinite(param.grad).all():
            raise RuntimeError(
                f"Invalid gradient detected: {name}"
            )

    if not has_gradient:
        raise RuntimeError("No gradients found.")

    return True


# ============================================================
# 4. Run One Experiment
# ============================================================

def run_experiment(
    model,
    initial_state,
    samples,
    batch_size,
    max_length,
    experiment_id
):

    print("\n" + "=" * 65)

    print(
        f"Experiment {experiment_id}: "
        f"Batch={batch_size}, Max Length={max_length}"
    )

    batch = None
    outputs = None
    loss = None
    optimizer = None

    try:

        # Restore identical model parameters.
        model.load_state_dict(initial_state)
        model.zero_grad(set_to_none=True)

        batch, rows = build_batch(
            samples,
            batch_size,
            max_length
        )

        print("\n[Batch Information]")

        for i, row in enumerate(rows):

            print(
                f"Sample {i}: "
                f"Real={row['real_length']}, "
                f"Padding={max_length-row['real_length']}, "
                f"Supervised={row['valid_tokens']}"
            )

        input_shape = tuple(batch["input_ids"].shape)

        print("Input shape:", input_shape)

        valid_tokens = (
            batch["labels"] != -100
        ).sum().item()

        print("Total supervised tokens:", valid_tokens)

        # Independent model and optimizer update.
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE
        )

        parameter = next(model.parameters())

        parameter_before = parameter.detach()[:8].clone()

        optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # Forward
        start = time.perf_counter()

        outputs = model(
            **batch,
            use_cache=False
        )

        loss = outputs.loss

        torch.cuda.synchronize()

        forward_time = time.perf_counter() - start

        if not torch.isfinite(loss):
            raise RuntimeError("Loss is NaN or Inf.")

        print("\n[Forward]")
        print("Loss:", loss.item())
        print("Forward time:", round(forward_time, 4), "s")

        # Backward
        start = time.perf_counter()

        loss.backward()

        torch.cuda.synchronize()

        backward_time = time.perf_counter() - start

        validate_gradients(model)

        print("\n[Backward]")
        print("Backward time:", round(backward_time, 4), "s")
        print("Gradient validation: SUCCESS")

        # Optimizer
        start = time.perf_counter()

        optimizer.step()

        torch.cuda.synchronize()

        optimizer_time = time.perf_counter() - start

        parameter_after = parameter.detach()[:8]

        difference = (
            parameter_after - parameter_before
        ).abs().max().item()

        if difference == 0:
            raise RuntimeError("Parameters did not update.")

        # Memory
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()

        total_time = (
            forward_time
            + backward_time
            + optimizer_time
        )

        print("\n[Optimizer]")
        print("Optimizer time:", round(optimizer_time, 4), "s")
        print("Max parameter difference:", difference)

        print("\n[Memory]")
        print(
            "Peak Allocated:",
            round(peak_allocated / 1024**3, 3),
            "GiB"
        )
        print(
            "Peak Reserved:",
            round(peak_reserved / 1024**3, 3),
            "GiB"
        )

        print("\nStatus: SUCCESS")

        return {
            "batch_size": batch_size,
            "max_length": max_length,
            "input_shape": input_shape,
            "real_lengths": [x["real_length"] for x in rows],
            "supervised_tokens": valid_tokens,
            "loss": loss.item(),
            "forward_time": forward_time,
            "backward_time": backward_time,
            "optimizer_time": optimizer_time,
            "total_time": total_time,
            "peak_allocated_gib": peak_allocated / 1024**3,
            "peak_reserved_gib": peak_reserved / 1024**3,
            "parameter_difference": difference,
            "status": "SUCCESS"
        }

    except torch.cuda.OutOfMemoryError:

        print("Status: CUDA OUT OF MEMORY")

        return {
            "batch_size": batch_size,
            "max_length": max_length,
            "status": "OOM"
        }

    except Exception as e:

        print("Status: FAILED")
        print("Error:", repr(e))

        return {
            "batch_size": batch_size,
            "max_length": max_length,
            "status": "FAILED",
            "error": str(e)
        }

    finally:

        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        model.zero_grad(set_to_none=True)

        del optimizer
        del batch
        del outputs
        del loss

        gc.collect()
        torch.cuda.empty_cache()


# ============================================================
# 5. Main
# ============================================================

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")

    torch.manual_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)

    print("=" * 65)
    print("Real Batch GPU Memory Benchmark")
    print("=" * 65)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    samples = load_samples()

    print("\n[2] Loading Model")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=DTYPE,
        low_cpu_mem_usage=True
    )

    model.to(DEVICE)
    model.train()
    model.config.use_cache = False

    print("Model loaded.")

    # Save initial weights on CPU.
    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    results = []

    print("\n[3] Running Real Batch Experiments")

    for index, (batch_size, max_length) in enumerate(
        CONFIGS, start=1
    ):

        result = run_experiment(
            model,
            initial_state,
            samples,
            batch_size,
            max_length,
            index
        )

        results.append(result)

    os.makedirs(
        os.path.dirname(OUTPUT_PATH),
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 65)
    print("FINAL RESULTS")
    print("=" * 65)

    for r in results:

        print(
            f"Batch={r['batch_size']} | "
            f"Length={r['max_length']} | "
            f"Status={r['status']} | "
            f"Peak={r.get('peak_allocated_gib', 'N/A')}"
        )

    print("\nSaved:", OUTPUT_PATH)
    print("Benchmark completed.")

    del initial_state
    del model

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
