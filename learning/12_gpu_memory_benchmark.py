import os
import json
import gc
import time
import copy

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# 10.3 Controlled GPU Memory Benchmark
# Qwen2.5-0.5B-Instruct / Tesla P100 16GB
# ============================================================

MODEL_PATH = os.path.expanduser(
    "~/Levi/models/Qwen2.5-0.5B-Instruct"
)

DATA_PATH = os.path.expanduser(
    "~/Levi/datasets/align_anything_zh/processed/filtered/train_filtered.jsonl"
)

DEVICE = "cuda:0"
DTYPE = torch.float32
LEARNING_RATE = 2e-5

# Micro Batch Size, Sequence Length
CONFIGS = [
    (1, 128),
    (1, 256),
    (1, 512),
    (1, 1024),
    (2, 256),
]


# ============================================================
# 1. Environment
# ============================================================

def print_environment():

    print("=" * 65)
    print("Controlled GPU Memory Benchmark")
    print("=" * 65)

    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

    props = torch.cuda.get_device_properties(0)

    print(
        "Total GPU Memory: %.2f GiB"
        % (props.total_memory / 1024**3)
    )

    print("Model dtype:", DTYPE)


# ============================================================
# 2. Load One Real Sample
# ============================================================

def load_sample():

    print("\n[1] Loading Real Training Sample")

    with open(DATA_PATH, encoding="utf-8") as f:

        for line in f:

            item = json.loads(line)

            if len(item["input_ids"]) >= 1024:

                print("Original length:", len(item["input_ids"]))
                print("Prompt length:", item["prompt_length"])
                print("Answer length:", item["answer_length"])

                return item

    raise RuntimeError(
        "No sample with at least 1024 tokens found."
    )


# ============================================================
# 3. Construct Controlled Batch
# ============================================================

def build_batch(sample, batch_size, seq_length, pad_token_id):

    original_ids = sample["input_ids"]
    original_labels = sample["labels"]

    # Find the first supervised token.
    answer_positions = [
        i for i, token in enumerate(original_labels)
        if token != -100
    ]

    if not answer_positions:
        raise ValueError("Sample has no supervised tokens.")

    answer_start = answer_positions[0]

    prompt_ids = original_ids[:answer_start]
    answer_ids = original_ids[answer_start:]

    answer_labels = original_labels[answer_start:]

    answer_length = len(answer_labels)

    # Verify that the answer is fully supervised.
    if any(x == -100 for x in answer_labels):
        raise ValueError(
            "Unexpected ignored labels inside answer."
        )

    if answer_length > seq_length:
        raise ValueError(
            f"Answer length {answer_length} exceeds "
            f"Sequence Length {seq_length}."
        )

    # Preserve the complete answer.
    # Truncate the prompt from its left side.
    prompt_budget = seq_length - answer_length

    if prompt_budget > 0:
        prompt_ids = prompt_ids[-prompt_budget:]
    else:
        prompt_ids = []

    input_ids = prompt_ids + answer_ids

    labels = (
        [-100] * len(prompt_ids)
        + answer_labels
    )

    real_length = len(input_ids)
    padding_length = seq_length - real_length

    input_ids += [pad_token_id] * padding_length
    labels += [-100] * padding_length

    attention_mask = (
        [1] * real_length
        + [0] * padding_length
    )

    # Duplicate the same sample to control data variation.
    batch = {
        "input_ids": torch.tensor(
            [input_ids.copy() for _ in range(batch_size)],
            dtype=torch.long,
            device=DEVICE
        ),

        "attention_mask": torch.tensor(
            [attention_mask.copy() for _ in range(batch_size)],
            dtype=torch.long,
            device=DEVICE
        ),

        "labels": torch.tensor(
            [labels.copy() for _ in range(batch_size)],
            dtype=torch.long,
            device=DEVICE
        )
    }

    valid_tokens = (
        batch["labels"] != -100
    ).sum(dim=1)

    if not torch.all(valid_tokens > 0):
        raise ValueError("Batch contains empty supervision.")

    return batch, answer_length, real_length


# ============================================================
# 4. Check Gradient Finiteness
# ============================================================

def check_gradients(model):

    for name, param in model.named_parameters():

        if param.grad is None:
            continue

        if not torch.isfinite(param.grad).all().item():

            print("Invalid gradient:", name)

            return False

    return True


# ============================================================
# 5. Run One Controlled Experiment
# ============================================================

def benchmark(
    model,
    initial_state,
    sample,
    batch_size,
    seq_length,
    pad_token_id,
    experiment_id
):

    print("\n" + "=" * 65)

    print(
        f"Experiment {experiment_id}: "
        f"Batch Size={batch_size}, "
        f"Sequence Length={seq_length}"
    )

    optimizer = None
    batch = None
    outputs = None
    loss = None

    try:

        # ----------------------------------------------------
        # A. Reset model to identical initial weights
        # ----------------------------------------------------

        model.load_state_dict(
            initial_state,
            strict=True
        )

        model.zero_grad(set_to_none=True)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE
        )

        # ----------------------------------------------------
        # B. Build identical training data
        # ----------------------------------------------------

        batch, answer_length, real_length = build_batch(
            sample,
            batch_size,
            seq_length,
            pad_token_id
        )

        print("Answer tokens per sample:", answer_length)
        print("Real sequence length:", real_length)

        print(
            "Effective Batch Size:",
            batch_size
        )

        print(
            "Valid supervision tokens:",
            (batch["labels"] != -100).sum().item()
        )

        # Save a small parameter sample for update verification.
        parameter = next(model.parameters())

        parameter_before = (
            parameter.detach()[:8].clone()
        )

        optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize()

        # Reset memory peak statistics after setup.
        torch.cuda.reset_peak_memory_stats()

        # ----------------------------------------------------
        # C. Forward
        # ----------------------------------------------------

        start = time.perf_counter()

        outputs = model(
            **batch,
            use_cache=False
        )

        loss = outputs.loss

        torch.cuda.synchronize()

        forward_time = time.perf_counter() - start

        print("Loss:", loss.item())

        if not torch.isfinite(loss).item():
            raise ValueError("Loss is NaN or Inf.")

        # ----------------------------------------------------
        # D. Backward
        # ----------------------------------------------------

        start = time.perf_counter()

        loss.backward()

        torch.cuda.synchronize()

        backward_time = time.perf_counter() - start

        if not check_gradients(model):
            raise ValueError("Invalid gradients detected.")

        # ----------------------------------------------------
        # E. Optimizer Step
        # ----------------------------------------------------

        start = time.perf_counter()

        optimizer.step()

        torch.cuda.synchronize()

        optimizer_time = time.perf_counter() - start

        # ----------------------------------------------------
        # F. Parameter Update Verification
        # ----------------------------------------------------

        parameter_after = parameter.detach()[:8]

        max_difference = (
            parameter_after - parameter_before
        ).abs().max().item()

        update_success = max_difference > 0

        if not update_success:
            raise ValueError("Parameters were not updated.")

        # ----------------------------------------------------
        # G. Memory Statistics
        # ----------------------------------------------------

        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()

        peak_allocated = (
            torch.cuda.max_memory_allocated()
        )

        peak_reserved = (
            torch.cuda.max_memory_reserved()
        )

        total_time = (
            forward_time
            + backward_time
            + optimizer_time
        )

        print("\n[Timing]")

        print("Forward: %.3f s" % forward_time)
        print("Backward: %.3f s" % backward_time)
        print("Optimizer: %.3f s" % optimizer_time)
        print("Total: %.3f s" % total_time)

        print("\n[Memory]")

        print(
            "Current Allocated: %.3f GiB"
            % (allocated / 1024**3)
        )

        print(
            "Current Reserved: %.3f GiB"
            % (reserved / 1024**3)
        )

        print(
            "Peak Allocated: %.3f GiB"
            % (peak_allocated / 1024**3)
        )

        print(
            "Peak Reserved: %.3f GiB"
            % (peak_reserved / 1024**3)
        )

        print("\n[Verification]")

        print("Loss finite: SUCCESS")
        print("Gradients finite: SUCCESS")
        print("Parameter update: SUCCESS")
        print("Max parameter difference:", max_difference)

        print("Status: SUCCESS")

        return {
            "batch_size": batch_size,
            "sequence_length": seq_length,
            "answer_tokens": answer_length,
            "loss": loss.item(),
            "forward_time": forward_time,
            "backward_time": backward_time,
            "optimizer_time": optimizer_time,
            "total_time": total_time,
            "allocated": allocated / 1024**3,
            "reserved": reserved / 1024**3,
            "peak_allocated": peak_allocated / 1024**3,
            "peak_reserved": peak_reserved / 1024**3,
            "status": "SUCCESS"
        }

    except torch.cuda.OutOfMemoryError:

        print("Status: CUDA OUT OF MEMORY")

        return {
            "batch_size": batch_size,
            "sequence_length": seq_length,
            "status": "OOM"
        }

    except Exception as e:

        print("Status: FAILED")
        print("Reason:", repr(e))

        return {
            "batch_size": batch_size,
            "sequence_length": seq_length,
            "status": "FAILED",
            "reason": str(e)
        }

    finally:

        model.zero_grad(set_to_none=True)

        del optimizer
        del batch
        del outputs
        del loss

        gc.collect()
        torch.cuda.empty_cache()


# ============================================================
# 6. Main
# ============================================================

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    print_environment()

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True
    )

    pad_token_id = tokenizer.pad_token_id

    print("Pad Token ID:", pad_token_id)

    sample = load_sample()

    print("\n[2] Loading Model")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=DTYPE,
        low_cpu_mem_usage=True
    )

    model.to(DEVICE)

    model.train()
    model.config.use_cache = False

    print("Model:", model.__class__.__name__)

    print(
        "Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    # Save the identical initial model state on CPU.
    print("\n[3] Saving Initial Model Weights")

    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    print("Initial state saved.")

    results = []

    print("\n[4] Running Controlled Experiments")

    for index, (batch_size, seq_length) in enumerate(
        CONFIGS, start=1
    ):

        result = benchmark(
            model=model,
            initial_state=initial_state,
            sample=sample,
            batch_size=batch_size,
            seq_length=seq_length,
            pad_token_id=pad_token_id,
            experiment_id=index
        )

        results.append(result)

    # --------------------------------------------------------
    # Final Summary
    # --------------------------------------------------------

    print("\n" + "=" * 90)
    print("FINAL CONTROLLED BENCHMARK RESULTS")
    print("=" * 90)

    print(
        f"{'Batch':>6} "
        f"{'Length':>8} "
        f"{'Peak GiB':>10} "
        f"{'Reserved':>10} "
        f"{'Time(s)':>10} "
        f"{'Status':>12}"
    )

    for r in results:

        print(
            f"{r['batch_size']:>6} "
            f"{r['sequence_length']:>8} "
            f"{r.get('peak_allocated', 0):>10.3f} "
            f"{r.get('peak_reserved', 0):>10.3f} "
            f"{r.get('total_time', 0):>10.3f} "
            f"{r['status']:>12}"
        )

    output_path = os.path.expanduser(
        "~/Levi/trl/runs/gpu_memory_benchmark.json"
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:

        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\nResults saved to:", output_path)

    del initial_state
    del model

    gc.collect()
    torch.cuda.empty_cache()

    print("\nBenchmark completed.")


if __name__ == "__main__":
    main()
