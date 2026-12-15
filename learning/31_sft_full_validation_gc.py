"""
11.12 - Full Validation + Real Long Sequence SFT

Compare:
    8 GPUs, global batch 32
    8 GPUs, global batch 64

Both configurations use:
    6400 identical training samples
    All 2059 validation samples
    Real sequence lengths <= 1024
    LR 5e-6, FP32, AdamW
    Evaluation at 0/1600/3200/4800/6400 samples

No checkpoint weights are saved in this experiment.
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path("~/Levi").expanduser()

MODEL_PATH = ROOT / "models/Qwen2.5-0.5B-Instruct"

DATA_DIR = (
    ROOT / "datasets/align_anything_zh/processed/filtered"
)

TRAIN_PATH = DATA_DIR / "train_filtered.jsonl"
VAL_PATH = DATA_DIR / "validation_filtered.jsonl"

REPORT_DIR = ROOT / "trl/runs"

SEED = 42
WORLD_SIZE = 8

TRAIN_COUNT = 6400
EXPECTED_TRAIN_ROWS = 100939
EXPECTED_VAL_ROWS = 2059

MAX_LENGTH = 1024
MICRO_BATCH = 1

LEARNING_RATE = 5e-6
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

EVAL_AT = [0, 1600, 3200, 4800, 6400]


# ============================================================
# 2. Distributed helpers
# ============================================================

def setup_ddp():
    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if world_size != WORLD_SIZE:
        raise RuntimeError(
            f"Expected {WORLD_SIZE} ranks, got {world_size}"
        )

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}")

    return rank, device


def barrier(device):
    torch.cuda.synchronize(device)
    dist.barrier()


def reduce_value(value, device, mode="sum"):
    tensor = torch.tensor(
        [float(value)],
        dtype=torch.float64,
        device=device
    )

    op = (
        dist.ReduceOp.MAX
        if mode == "max"
        else dist.ReduceOp.SUM
    )

    dist.all_reduce(tensor, op=op)

    return tensor.item()


def gather_values(value, device):
    tensor = torch.tensor(
        [float(value)],
        dtype=torch.float64,
        device=device
    )

    gathered = [
        torch.zeros_like(tensor)
        for _ in range(WORLD_SIZE)
    ]

    dist.all_gather(gathered, tensor)
    return [x.item() for x in gathered]


# ============================================================
# 3. Data
# ============================================================

def parse_item(item, index):
    ids = item["input_ids"]
    mask = item["attention_mask"]
    labels = item["labels"]

    if not (
        2 <= len(ids) <= MAX_LENGTH
        and len(ids) == len(mask) == len(labels)
    ):
        raise ValueError(
            f"Invalid sequence at dataset index {index}"
        )

    if any(x != 1 for x in mask):
        raise ValueError(
            f"Unexpected attention mask at index {index}"
        )

    tokens = sum(x != -100 for x in labels[1:])

    if tokens <= 0:
        raise ValueError(
            f"No supervised targets at index {index}"
        )

    return {
        "index": index,
        "input_ids": ids,
        "attention_mask": mask,
        "labels": labels,
        "input_tokens": len(ids),
        "supervised_tokens": tokens,
    }


def count_rows(path):
    with open(path, "rb") as f:
        return sum(1 for line in f if line.strip())


def load_train_data():
    total_rows = count_rows(TRAIN_PATH)

    if total_rows != EXPECTED_TRAIN_ROWS:
        raise RuntimeError(
            f"Train row count changed: {total_rows}"
        )

    # Sample across the full 100939-row dataset.
    rng = random.Random(SEED)
    selected_indices = rng.sample(
        range(total_rows), TRAIN_COUNT
    )

    requested = set(selected_indices)
    loaded = {}

    with open(TRAIN_PATH, encoding="utf-8") as f:
        for index, line in enumerate(f):
            if index not in requested:
                continue

            loaded[index] = parse_item(
                json.loads(line), index
            )

    if len(loaded) != TRAIN_COUNT:
        raise RuntimeError("Missing selected training rows")

    # Preserve exactly the same ordered samples
    # in both global-batch experiments.
    samples = [loaded[i] for i in selected_indices]

    digest = hashlib.sha256(
        json.dumps(selected_indices).encode("utf-8")
    ).hexdigest()

    return samples, digest


def load_full_validation():
    samples = []

    with open(VAL_PATH, encoding="utf-8") as f:
        for index, line in enumerate(f):
            if line.strip():
                samples.append(
                    parse_item(json.loads(line), index)
                )

    if len(samples) != EXPECTED_VAL_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_VAL_ROWS} validation rows, "
            f"found {len(samples)}"
        )

    return samples


def to_device(sample, device):
    return {
        key: torch.tensor(
            [sample[key]],
            dtype=torch.long,
            device=device
        )
        for key in (
            "input_ids",
            "attention_mask",
            "labels"
        )
    }


def length_statistics(samples):
    lengths = sorted(x["input_tokens"] for x in samples)

    def percentile(p):
        index = math.ceil(p * len(lengths)) - 1
        return lengths[max(0, index)]

    return {
        "min": lengths[0],
        "median": percentile(0.50),
        "p90": percentile(0.90),
        "p95": percentile(0.95),
        "p99": percentile(0.99),
        "max": lengths[-1],
        "length_ge_512": sum(x >= 512 for x in lengths),
        "length_ge_768": sum(x >= 768 for x in lengths),
        "length_ge_900": sum(x >= 900 for x in lengths),
        "length_eq_1024": sum(x == 1024 for x in lengths),
    }


# ============================================================
# 4. Full validation, distributed across GPUs
# ============================================================

@torch.inference_mode()
def validate(model, validation, rank, device):
    # Evaluate the underlying model without DDP forward
    # collectives, because ranks may have unequal counts.
    model.eval()

    barrier(device)
    start = time.perf_counter()

    local_loss_sum = 0.0
    local_tokens = 0
    local_input_tokens = 0
    local_count = 0

    local_samples = validation[rank::WORLD_SIZE]

    for sample in local_samples:
        batch = to_device(sample, device)

        output = model(
            **batch,
            use_cache=False
        )

        loss = output.loss

        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite validation loss")

        tokens = sample["supervised_tokens"]

        local_loss_sum += loss.item() * tokens
        local_tokens += tokens
        local_input_tokens += sample["input_tokens"]
        local_count += 1

        del batch, output, loss

    torch.cuda.synchronize(device)

    local_elapsed = time.perf_counter() - start

    total_loss_sum = reduce_value(
        local_loss_sum, device
    )

    total_tokens = reduce_value(
        local_tokens, device
    )

    total_input = reduce_value(
        local_input_tokens, device
    )

    total_count = int(
        reduce_value(local_count, device)
    )

    elapsed = reduce_value(
        local_elapsed, device, mode="max"
    )

    if total_count != EXPECTED_VAL_ROWS:
        raise RuntimeError("Validation sample mismatch")

    mean_loss = total_loss_sum / total_tokens

    model.train()

    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "samples": total_count,
        "input_tokens": int(total_input),
        "supervised_tokens": int(total_tokens),
        "seconds": elapsed,
    }


# ============================================================
# 5. Main experiment
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--global-batch",
        type=int,
        required=True,
        choices=[32, 64]
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    program_start = time.perf_counter()

    rank, device = setup_ddp()

    batch_size = args.global_batch
    accumulation = batch_size // WORLD_SIZE
    total_steps = TRAIN_COUNT // batch_size

    report_path = (
        REPORT_DIR
        / f"day8_fullval_gc_b{batch_size}.json"
    )

    try:
        if report_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite: {report_path}"
            )

        random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        if rank == 0:
            print("=" * 72)
            print("11.12 - FULL VALIDATION / LONG SEQUENCE")
            print("=" * 72)
            print("GPUs:", WORLD_SIZE)
            print("Global batch:", batch_size)
            print("Accumulation per GPU:", accumulation)
            print("Optimizer steps:", total_steps)
            print("Train samples:", TRAIN_COUNT)
            print("Full validation samples:", EXPECTED_VAL_ROWS)
            print("Max length:", MAX_LENGTH)
            print("LR:", LEARNING_RATE)

        # ----------------------------------------------------
        # Load data
        # ----------------------------------------------------

        train_data, fingerprint = load_train_data()
        val_data = load_full_validation()

        train_lengths = length_statistics(train_data)
        val_lengths = length_statistics(val_data)

        total_train_input = sum(
            x["input_tokens"] for x in train_data
        )
        total_train_supervised = sum(
            x["supervised_tokens"] for x in train_data
        )

        if rank == 0:
            print("\n[1] Data ready")
            print("Fingerprint:", fingerprint)
            print("Train length stats:", train_lengths)
            print("Validation length stats:", val_lengths)
            print("Train input tokens:", total_train_input)
            print("Train supervised tokens:", total_train_supervised)

        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_PATH),
            dtype=torch.float32,
            low_cpu_mem_usage=True
        ).to(device)

        model.config.use_cache = False

        # Reduce activation memory by recomputing selected
        # forward activations during backward.
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False
            }
        )

        if not model.is_gradient_checkpointing:
            raise RuntimeError(
                "Gradient checkpointing was not enabled"
            )

        if rank == 0:
            print(
                "[Memory] Gradient Checkpointing: ENABLED",
                flush=True
            )

        model.train()

        ddp_model = DDP(
            model,
            device_ids=[device.index],
            output_device=device.index,
            broadcast_buffers=False
        )

        optimizer = torch.optim.AdamW(
            ddp_model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            foreach=False
        )

        optimizer.zero_grad(set_to_none=True)

        barrier(device)
        torch.cuda.reset_peak_memory_stats(device)

        # ----------------------------------------------------
        # Initial validation
        # ----------------------------------------------------

        validation_history = []
        training_history = []

        if rank == 0:
            print("\n[2] Full validation before training")

        initial = validate(
            model, val_data, rank, device
        )

        initial["samples_seen"] = 0
        initial["optimizer_step"] = 0

        validation_history.append(initial)

        if rank == 0:
            print(
                f"Samples=0 | "
                f"ValLoss={initial['loss']:.6f} | "
                f"PPL={initial['perplexity']:.4f} | "
                f"EvalTime={initial['seconds']:.2f}s"
            )

        # ----------------------------------------------------
        # Train with separate wall-clock timers
        # ----------------------------------------------------

        training_seconds = 0.0
        validation_seconds = initial["seconds"]

        step_count = 0

        if rank == 0:
            print("\n[3] Training")

        for step in range(1, total_steps + 1):

            start_index = (step - 1) * batch_size

            global_group = train_data[
                start_index:start_index + batch_size
            ]

            local_start = rank * accumulation

            local_group = global_group[
                local_start:local_start + accumulation
            ]

            local_tokens = sum(
                x["supervised_tokens"] for x in local_group
            )

            global_tokens = reduce_value(
                local_tokens, device
            )

            optimizer.zero_grad(set_to_none=True)

            barrier(device)
            step_start = time.perf_counter()

            local_loss_sum = 0.0

            for micro_idx, sample in enumerate(local_group):

                context = (
                    ddp_model.no_sync()
                    if micro_idx < accumulation - 1
                    else nullcontext()
                )

                with context:
                    batch = to_device(sample, device)

                    output = ddp_model(
                        **batch,
                        use_cache=False
                    )

                    loss = output.loss

                    if not torch.isfinite(loss).item():
                        raise RuntimeError(
                            f"Non-finite loss at step {step}"
                        )

                    # DDP averages gradients across ranks.
                    # Compensate to recover global
                    # supervised-token weighted gradients.
                    weight = (
                        WORLD_SIZE
                        * sample["supervised_tokens"]
                        / global_tokens
                    )

                    try:
                        (loss * weight).backward()
                    except torch.cuda.OutOfMemoryError:
                        print(
                            f"[OOM DIAGNOSTIC] "
                            f"Rank={rank}, "
                            f"Step={step}, "
                            f"Micro={micro_idx + 1}, "
                            f"SampleIndex={sample['index']}, "
                            f"SequenceLength={sample['input_tokens']}, "
                            f"SupervisedTokens={sample['supervised_tokens']}",
                            flush=True
                        )
                        raise

                    local_loss_sum += (
                        loss.detach().item()
                        * sample["supervised_tokens"]
                    )

                    del batch, output, loss

            grad_norm = torch.nn.utils.clip_grad_norm_(
                ddp_model.parameters(),
                max_norm=MAX_GRAD_NORM,
                error_if_nonfinite=True
            )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            torch.cuda.synchronize(device)

            local_step_time = (
                time.perf_counter() - step_start
            )

            step_time = reduce_value(
                local_step_time, device, mode="max"
            )

            global_loss_sum = reduce_value(
                local_loss_sum, device
            )

            step_loss = global_loss_sum / global_tokens

            training_seconds += step_time
            step_count += 1

            samples_seen = step * batch_size

            if rank == 0:
                training_history.append({
                    "optimizer_step": step,
                    "samples_seen": samples_seen,
                    "loss": step_loss,
                    "step_seconds": step_time,
                    "supervised_tokens": int(global_tokens),
                    "grad_norm": grad_norm.item(),
                })

            if step == 1 or step % 25 == 0:
                if rank == 0:
                    print(
                        f"Step={step:3d}/{total_steps} | "
                        f"Samples={samples_seen:4d} | "
                        f"TrainLoss={step_loss:.4f} | "
                        f"StepTime={step_time:.3f}s"
                    )

            # ----------------------------------------------
            # Evaluate at identical sample budgets
            # ----------------------------------------------

            if samples_seen in EVAL_AT:
                result = validate(
                    model, val_data, rank, device
                )

                result["samples_seen"] = samples_seen
                result["optimizer_step"] = step

                validation_seconds += result["seconds"]
                validation_history.append(result)

                if rank == 0:
                    print(
                        f"[Validation] "
                        f"Samples={samples_seen:4d} | "
                        f"Step={step:3d} | "
                        f"ValLoss={result['loss']:.6f} | "
                        f"PPL={result['perplexity']:.4f} | "
                        f"EvalTime={result['seconds']:.2f}s"
                    )

        # ----------------------------------------------------
        # Memory / runtime
        # ----------------------------------------------------

        local_peak = (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        )

        per_gpu_peak = gather_values(
            local_peak, device
        )

        barrier(device)

        local_runtime = (
            time.perf_counter() - program_start
        )

        total_runtime = reduce_value(
            local_runtime, device, mode="max"
        )

        if len(validation_history) != len(EVAL_AT):
            raise RuntimeError("Validation checkpoint count mismatch")

        if step_count != total_steps:
            raise RuntimeError("Training step count mismatch")

        # ----------------------------------------------------
        # Save report
        # ----------------------------------------------------

        if rank == 0:
            best = min(
                validation_history,
                key=lambda x: x["loss"]
            )
            final = validation_history[-1]

            report = {
                "stage": "11.12",
                "gpu_count": WORLD_SIZE,
                "global_batch": batch_size,
                "micro_batch_per_gpu": MICRO_BATCH,
                "accumulation_per_gpu": accumulation,
                "optimizer_steps": total_steps,
                "training_samples": TRAIN_COUNT,
                "max_sequence_length": MAX_LENGTH,
                "learning_rate": LEARNING_RATE,
                "seed": SEED,
                "train_fingerprint": fingerprint,
                "train_length_statistics": train_lengths,
                "validation_length_statistics": val_lengths,
                "train_input_tokens": total_train_input,
                "train_supervised_tokens": total_train_supervised,
                "validation_samples": EXPECTED_VAL_ROWS,
                "training_seconds": training_seconds,
                "validation_seconds": validation_seconds,
                "total_runtime_seconds": total_runtime,
                "average_step_seconds": (
                    training_seconds / total_steps
                ),
                "samples_per_second": (
                    TRAIN_COUNT / training_seconds
                ),
                "input_tokens_per_second": (
                    total_train_input / training_seconds
                ),
                "supervised_tokens_per_second": (
                    total_train_supervised / training_seconds
                ),
                "per_gpu_peak_gib": per_gpu_peak,
                "max_per_gpu_peak_gib": max(per_gpu_peak),
                "initial_validation": initial,
                "best_validation": best,
                "final_validation": final,
                "validation_history": validation_history,
                "training_history": training_history,
            }

            REPORT_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            with open(
                report_path, "x", encoding="utf-8"
            ) as f:
                json.dump(
                    report,
                    f,
                    indent=2,
                    ensure_ascii=False
                )

            print("\n" + "=" * 72)
            print("FINAL FULL-VALIDATION SUMMARY")
            print("=" * 72)

            print("Global Batch:", batch_size)
            print("Optimizer Steps:", total_steps)
            print("Training Samples:", TRAIN_COUNT)
            print("Validation Samples:", EXPECTED_VAL_ROWS)
            print("Train Max Length:", train_lengths["max"])
            print("Val Max Length:", val_lengths["max"])

            print(
                f"Initial Validation Loss: {initial['loss']:.6f}"
            )
            print(
                f"Best Validation Loss: {best['loss']:.6f}"
            )
            print(
                f"Best at Samples: {best['samples_seen']}"
            )
            print(
                f"Final Validation Loss: {final['loss']:.6f}"
            )
            print(
                f"Final PPL: {final['perplexity']:.4f}"
            )

            print(
                f"Training Time: {training_seconds:.2f}s"
            )
            print(
                f"Validation Time: {validation_seconds:.2f}s"
            )
            print(
                f"Total Runtime: {total_runtime:.2f}s"
            )
            print(
                f"Input Tokens/s: "
                f"{total_train_input / training_seconds:.2f}"
            )
            print(
                f"Peak Per-GPU Allocated: "
                f"{max(per_gpu_peak):.3f} GiB"
            )

            print("Report:", report_path)
            print("Training Status: SUCCESS")

    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
