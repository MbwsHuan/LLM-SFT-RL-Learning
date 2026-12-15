"""
11.11 - Eight-GPU SFT Batch Size Comparison

Compare global batch: 8 / 16 / 32 / 64.

Fixed:
    GPUs: 8
    Model: Qwen2.5-0.5B-Instruct
    LR: 5e-6
    FP32
    Training samples: 3200 (identical order)
    Validation samples: 100 (identical subset)
    Evaluation every 640 training samples

Usage:
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc_per_node=8 \
learning/29_sft_batch_validation_comparison.py \
--global-batch 8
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
    ROOT
    / "datasets/align_anything_zh"
    / "processed/filtered"
)

TRAIN_PATH = DATA_DIR / "train_filtered.jsonl"
VAL_PATH = DATA_DIR / "validation_filtered.jsonl"

REPORT_DIR = ROOT / "trl/runs"

SEED = 42

WORLD_SIZE = 8
MICRO_BATCH = 1

TRAIN_SAMPLES = 3200
VAL_SAMPLES = 100

MAX_TRAIN_LENGTH = 512
MAX_VAL_LENGTH = 1024

CANDIDATE_POOL = 5000

EVAL_SAMPLES = [
    0,
    640,
    1280,
    1920,
    2560,
    3200,
]

LR = 5e-6
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0


# ============================================================
# 2. DDP utilities
# ============================================================

def setup():

    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    local_rank = int(os.environ["LOCAL_RANK"])

    if world_size != WORLD_SIZE:
        raise RuntimeError(
            f"Expected {WORLD_SIZE} GPUs, got {world_size}"
        )

    torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}")

    return rank, device


def synchronize(device):

    torch.cuda.synchronize(device)
    dist.barrier()


def reduce_number(value, device, mode="sum"):

    tensor = torch.tensor(
        [float(value)],
        device=device,
        dtype=torch.float64
    )

    operation = (
        dist.ReduceOp.MAX
        if mode == "max"
        else dist.ReduceOp.SUM
    )

    dist.all_reduce(tensor, op=operation)

    return tensor.item()


def gather_number(value, device):

    tensor = torch.tensor(
        [float(value)],
        device=device,
        dtype=torch.float64
    )

    result = [
        torch.zeros_like(tensor)
        for _ in range(WORLD_SIZE)
    ]

    dist.all_gather(result, tensor)

    return [x.item() for x in result]


# ============================================================
# 3. Dataset preparation
# ============================================================

def get_valid_samples(path, max_length, limit=None):

    samples = []

    with open(path, "r", encoding="utf-8") as f:

        for index, line in enumerate(f):

            item = json.loads(line)

            ids = item["input_ids"]
            mask = item["attention_mask"]
            labels = item["labels"]

            if not (
                2 <= len(ids) <= max_length
                and len(ids) == len(mask) == len(labels)
            ):
                continue

            supervised = sum(
                x != -100 for x in labels[1:]
            )

            if supervised <= 0:
                continue

            samples.append({
                "index": index,
                "input_ids": ids,
                "attention_mask": mask,
                "labels": labels,
                "supervised_tokens": supervised,
                "input_tokens": len(ids),
            })

            if limit is not None and len(samples) >= limit:
                break

    return samples


def prepare_train_data():

    eligible = get_valid_samples(
        TRAIN_PATH,
        MAX_TRAIN_LENGTH,
        CANDIDATE_POOL
    )

    if len(eligible) < TRAIN_SAMPLES:
        raise RuntimeError(
            "Insufficient eligible training samples"
        )

    rng = random.Random(SEED)
    rng.shuffle(eligible)

    selected = eligible[:TRAIN_SAMPLES]

    indices = [x["index"] for x in selected]

    fingerprint = hashlib.sha256(
        json.dumps(indices).encode("utf-8")
    ).hexdigest()

    return selected, fingerprint


def prepare_validation_data():

    # Same selection rule as experiment 24:
    # sample 100 indices from the 2059-row validation set.
    rng = random.Random(SEED)

    all_samples = get_valid_samples(
        VAL_PATH,
        MAX_VAL_LENGTH
    )

    if len(all_samples) != 2059:
        raise RuntimeError(
            "Validation dataset count differs from "
            "the previous experiments"
        )

    selected_indices = rng.sample(
        range(len(all_samples)),
        VAL_SAMPLES
    )

    selected = [
        all_samples[i]
        for i in selected_indices
    ]

    return selected, selected_indices


def make_batch(item, device):

    return {
        key: torch.tensor(
            [item[key]],
            dtype=torch.long,
            device=device
        )
        for key in (
            "input_ids",
            "attention_mask",
            "labels"
        )
    }


# ============================================================
# 4. Distributed validation
# ============================================================

@torch.no_grad()
def evaluate(model, val_samples, rank, device):

    model.eval()

    synchronize(device)

    start = time.perf_counter()

    local_loss_sum = 0.0
    local_tokens = 0
    local_count = 0

    # Each GPU evaluates a distinct part of the same subset.
    local_samples = val_samples[rank::WORLD_SIZE]

    for sample in local_samples:

        batch = make_batch(sample, device)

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
        local_count += 1

        del batch, output

    global_loss_sum = reduce_number(
        local_loss_sum, device
    )

    global_tokens = reduce_number(
        local_tokens, device
    )

    global_count = int(
        reduce_number(local_count, device)
    )

    torch.cuda.synchronize(device)

    local_seconds = time.perf_counter() - start

    eval_seconds = reduce_number(
        local_seconds,
        device,
        mode="max"
    )

    if global_count != VAL_SAMPLES:
        raise RuntimeError("Validation count mismatch")

    mean_loss = global_loss_sum / global_tokens

    model.train()

    return {
        "validation_loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "validation_samples": global_count,
        "supervised_tokens": int(global_tokens),
        "eval_seconds": eval_seconds,
    }


# ============================================================
# 5. Training
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--global-batch",
        type=int,
        choices=[8, 16, 32, 64],
        required=True
    )

    args = parser.parse_args()

    program_start = time.perf_counter()

    rank, device = setup()

    global_batch = args.global_batch

    accumulation = global_batch // WORLD_SIZE

    steps = TRAIN_SAMPLES // global_batch

    report_path = (
        REPORT_DIR
        / f"day8_batch_comparison_b{global_batch}.json"
    )

    try:

        if report_path.exists():
            raise FileExistsError(
                f"Report exists: {report_path}"
            )

        random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        if rank == 0:

            print("=" * 72)
            print("11.11 - Eight-GPU SFT Batch Comparison")
            print("=" * 72)

            print("GPU count:", WORLD_SIZE)
            print("Global batch:", global_batch)
            print("Per-GPU accumulation:", accumulation)
            print("Optimizer steps:", steps)
            print("Training samples:", TRAIN_SAMPLES)
            print("Learning rate:", LR)

        # ----------------------------------------------------
        # Prepare data
        # ----------------------------------------------------

        train_samples, fingerprint = prepare_train_data()

        val_samples, val_indices = prepare_validation_data()

        if rank == 0:

            print("\n[1] Dataset ready")
            print("Train fingerprint:", fingerprint)
            print("Validation samples:", len(val_samples))

        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_PATH),
            dtype=torch.float32,
            low_cpu_mem_usage=True
        ).to(device)

        model.config.use_cache = False
        model.train()

        ddp_model = DDP(
            model,
            device_ids=[device.index],
            output_device=device.index,
            broadcast_buffers=False
        )

        optimizer = torch.optim.AdamW(
            ddp_model.parameters(),
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            foreach=False
        )

        optimizer.zero_grad(set_to_none=True)

        synchronize(device)

        # ----------------------------------------------------
        # Initial validation
        # ----------------------------------------------------

        validation_records = []
        step_records = []

        if rank == 0:
            print("\n[2] Initial validation")

        initial_val = evaluate(
            model,
            val_samples,
            rank,
            device
        )

        initial_val["samples_seen"] = 0
        initial_val["optimizer_step"] = 0

        validation_records.append(initial_val)

        if rank == 0:

            print(
                "Step 0 | "
                f"Val Loss={initial_val['validation_loss']:.6f} | "
                f"PPL={initial_val['perplexity']:.4f}"
            )

        # Reset peak after model initialization/first eval.
        torch.cuda.reset_peak_memory_stats(device)

        local_max_peak = 0.0
        training_seconds = 0.0
        validation_seconds = initial_val["eval_seconds"]

        total_input_tokens = 0
        total_supervised_tokens = 0

        # ----------------------------------------------------
        # Train all configurations on the same 3200 samples
        # ----------------------------------------------------

        if rank == 0:
            print("\n[3] Training")

        for step in range(1, steps + 1):

            start_index = (step - 1) * global_batch

            group = train_samples[
                start_index:start_index + global_batch
            ]

            local_start = rank * accumulation

            local_group = group[
                local_start:local_start + accumulation
            ]

            local_tokens = sum(
                x["supervised_tokens"]
                for x in local_group
            )

            local_input = sum(
                x["input_tokens"]
                for x in local_group
            )

            global_tokens = reduce_number(
                local_tokens, device
            )

            global_input = reduce_number(
                local_input, device
            )

            if global_tokens <= 0:
                raise RuntimeError("Empty global batch")

            optimizer.zero_grad(set_to_none=True)

            synchronize(device)

            step_start = time.perf_counter()

            local_loss_sum = 0.0

            for micro_index, sample in enumerate(local_group):

                # Only synchronize gradients on the final
                # backward pass of this accumulation group.
                context = (
                    ddp_model.no_sync()
                    if micro_index < accumulation - 1
                    else nullcontext()
                )

                with context:

                    batch = make_batch(sample, device)

                    output = ddp_model(
                        **batch,
                        use_cache=False
                    )

                    loss = output.loss

                    if not torch.isfinite(loss).item():
                        raise RuntimeError(
                            f"Non-finite loss at step {step}"
                        )

                    weight = (
                        WORLD_SIZE
                        * sample["supervised_tokens"]
                        / global_tokens
                    )

                    (loss * weight).backward()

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

            local_elapsed = (
                time.perf_counter() - step_start
            )

            step_seconds = reduce_number(
                local_elapsed,
                device,
                mode="max"
            )

            global_loss_sum = reduce_number(
                local_loss_sum, device
            )

            step_loss = global_loss_sum / global_tokens

            if not math.isfinite(step_loss):
                raise RuntimeError("Non-finite training loss")

            training_seconds += step_seconds

            total_input_tokens += int(global_input)
            total_supervised_tokens += int(global_tokens)

            local_max_peak = max(
                local_max_peak,
                torch.cuda.max_memory_allocated(device) / 1024**3
            )

            samples_seen = step * global_batch

            if rank == 0:

                step_records.append({
                    "step": step,
                    "samples_seen": samples_seen,
                    "loss": step_loss,
                    "supervised_tokens": int(global_tokens),
                    "step_seconds": step_seconds,
                    "gradient_norm": grad_norm.item()
                })

            if samples_seen in EVAL_SAMPLES:

                val_result = evaluate(
                    model,
                    val_samples,
                    rank,
                    device
                )

                val_result["samples_seen"] = samples_seen
                val_result["optimizer_step"] = step

                validation_records.append(val_result)

                validation_seconds += val_result["eval_seconds"]

                if rank == 0:

                    print(
                        f"Samples={samples_seen:4d} | "
                        f"Step={step:3d} | "
                        f"TrainLoss={step_loss:.4f} | "
                        f"ValLoss={val_result['validation_loss']:.6f} | "
                        f"PPL={val_result['perplexity']:.4f}"
                    )

        # ----------------------------------------------------
        # Aggregate GPU peaks and wall-clock runtime
        # ----------------------------------------------------

        gpu_peaks = gather_number(
            local_max_peak,
            device
        )

        synchronize(device)

        local_runtime = (
            time.perf_counter() - program_start
        )

        total_runtime = reduce_number(
            local_runtime,
            device,
            mode="max"
        )

        # ----------------------------------------------------
        # Results
        # ----------------------------------------------------

        if rank == 0:

            best_val = min(
                validation_records,
                key=lambda x: x["validation_loss"]
            )

            final_val = validation_records[-1]

            report = {
                "stage": "11.11",
                "gpu_count": WORLD_SIZE,
                "global_batch": global_batch,
                "micro_batch_per_gpu": MICRO_BATCH,
                "accumulation_per_gpu": accumulation,
                "optimizer_steps": steps,
                "training_samples": TRAIN_SAMPLES,
                "learning_rate": LR,
                "seed": SEED,
                "train_fingerprint": fingerprint,
                "validation_indices": val_indices,
                "input_tokens": total_input_tokens,
                "supervised_tokens": total_supervised_tokens,
                "training_seconds": training_seconds,
                "validation_seconds": validation_seconds,
                "total_runtime_seconds": total_runtime,
                "average_step_seconds": (
                    training_seconds / steps
                ),
                "samples_per_second": (
                    TRAIN_SAMPLES / training_seconds
                ),
                "input_tokens_per_second": (
                    total_input_tokens / training_seconds
                ),
                "supervised_tokens_per_second": (
                    total_supervised_tokens / training_seconds
                ),
                "per_gpu_peak_gib": gpu_peaks,
                "max_per_gpu_peak_gib": max(gpu_peaks),
                "initial_validation": initial_val,
                "best_validation": best_val,
                "final_validation": final_val,
                "validation_history": validation_records,
                "training_history": step_records,
            }

            REPORT_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            with open(
                report_path,
                "x",
                encoding="utf-8"
            ) as f:

                json.dump(
                    report,
                    f,
                    ensure_ascii=False,
                    indent=2
                )

            print("\n" + "=" * 72)
            print("FINAL TRAINING SUMMARY")
            print("=" * 72)

            print("Global Batch:", global_batch)
            print("Optimizer Steps:", steps)
            print("Training Samples:", TRAIN_SAMPLES)

            print(
                f"Initial Validation Loss: "
                f"{initial_val['validation_loss']:.6f}"
            )

            print(
                f"Best Validation Loss: "
                f"{best_val['validation_loss']:.6f}"
            )

            print(
                f"Best at Samples: "
                f"{best_val['samples_seen']}"
            )

            print(
                f"Final Validation Loss: "
                f"{final_val['validation_loss']:.6f}"
            )

            print(
                f"Training Time: "
                f"{training_seconds:.3f}s"
            )

            print(
                f"Validation Time: "
                f"{validation_seconds:.3f}s"
            )

            print(
                f"Total Runtime: "
                f"{total_runtime:.3f}s"
            )

            print(
                f"Samples/s: "
                f"{TRAIN_SAMPLES / training_seconds:.2f}"
            )

            print(
                f"Input Tokens/s: "
                f"{total_input_tokens / training_seconds:.2f}"
            )

            print(
                f"Peak GPU Memory: "
                f"{max(gpu_peaks):.3f} GiB"
            )

            print("Report:", report_path)
            print("Training Status: SUCCESS")

    finally:

        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
