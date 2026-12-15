"""
11.9 - SFT Strong Scaling Benchmark

Compare 1 / 2 / 4 / 8 Tesla P100 GPUs.

Fixed:
    Model: Qwen2.5-0.5B-Instruct
    Precision: FP32
    Global batch: 8
    Optimizer steps: 50
    Samples: 400
    Max sequence length: 512
    Learning rate: 5e-6

Reports:
    ~/Levi/trl/runs/ddp_scaling_1gpu.json
    ~/Levi/trl/runs/ddp_scaling_2gpu.json
    ~/Levi/trl/runs/ddp_scaling_4gpu.json
    ~/Levi/trl/runs/ddp_scaling_8gpu.json
"""

import argparse
import gc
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

TRAIN_PATH = (
    ROOT / "datasets/align_anything_zh"
    / "processed/filtered/train_filtered.jsonl"
)

REPORT_DIR = ROOT / "trl/runs"

SEED = 42
GLOBAL_BATCH = 8
OPTIMIZER_STEPS = 50
MAX_LENGTH = 512

LEARNING_RATE = 5e-6
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

CANDIDATE_POOL_SIZE = 1000


# ============================================================
# 2. Distributed helpers
# ============================================================

def distributed():
    return (
        dist.is_available()
        and dist.is_initialized()
    )


def all_reduce_number(value, device, operation="sum"):

    tensor = torch.tensor(
        [float(value)],
        dtype=torch.float64,
        device=device,
    )

    if distributed():

        op = (
            dist.ReduceOp.MAX
            if operation == "max"
            else dist.ReduceOp.SUM
        )

        dist.all_reduce(tensor, op=op)

    return tensor.item()


def synchronize(device):

    torch.cuda.synchronize(device)

    if distributed():
        dist.barrier()


def initialize(world_size):

    if world_size == 1:

        torch.cuda.set_device(0)

        return (
            0,
            torch.device("cuda:0"),
        )

    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    actual_world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])

    if actual_world_size != world_size:
        raise RuntimeError(
            "World size mismatch: "
            f"{actual_world_size} != {world_size}"
        )

    torch.cuda.set_device(local_rank)

    device = torch.device(
        f"cuda:{local_rank}"
    )

    return rank, device


# ============================================================
# 3. Deterministic sample selection
# ============================================================

def load_samples():

    eligible = []

    with open(
        TRAIN_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        for index, line in enumerate(f):

            item = json.loads(line)

            ids = item["input_ids"]
            labels = item["labels"]
            mask = item["attention_mask"]

            if not (
                2 <= len(ids) <= MAX_LENGTH
                and len(ids) == len(labels) == len(mask)
            ):
                continue

            valid_tokens = sum(
                x != -100
                for x in labels[1:]
            )

            if valid_tokens <= 0:
                continue

            eligible.append({
                "index": index,
                "input_ids": ids,
                "attention_mask": mask,
                "labels": labels,
                "supervised_tokens": valid_tokens,
                "input_tokens": len(ids),
            })

            if len(eligible) >= CANDIDATE_POOL_SIZE:
                break

    required = OPTIMIZER_STEPS * GLOBAL_BATCH

    if len(eligible) < required:
        raise RuntimeError(
            "Insufficient eligible samples"
        )

    rng = random.Random(SEED)
    rng.shuffle(eligible)

    selected = eligible[:required]

    # Identical data should produce the same fingerprint
    # in all 1/2/4/8 GPU experiments.
    indices = [x["index"] for x in selected]

    fingerprint = hashlib.sha256(
        json.dumps(indices).encode("utf-8")
    ).hexdigest()

    return selected, fingerprint


def make_batch(sample, device):

    return {
        key: torch.tensor(
            [sample[key]],
            dtype=torch.long,
            device=device,
        )
        for key in (
            "input_ids",
            "attention_mask",
            "labels",
        )
    }


# ============================================================
# 4. Main training experiment
# ============================================================

def run(args):

    program_start = time.perf_counter()

    world_size = args.gpus

    if world_size not in (1, 2, 4, 8):
        raise ValueError("GPU count must be 1/2/4/8")

    if GLOBAL_BATCH % world_size != 0:
        raise ValueError(
            "Global batch must be divisible by GPU count"
        )

    rank, device = initialize(world_size)

    accumulation = GLOBAL_BATCH // world_size

    report_path = (
        REPORT_DIR
        / f"ddp_scaling_{world_size}gpu.json"
    )

    try:

        if report_path.exists():
            raise FileExistsError(
                "Existing report will not be overwritten: "
                + str(report_path)
            )

        random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        if rank == 0:

            print("=" * 72)
            print("11.9 - SFT Strong Scaling Benchmark")
            print("=" * 72)

            print("GPU count:", world_size)
            print("GPU model:", torch.cuda.get_device_name(device))
            print("Precision: FP32")
            print("Global batch:", GLOBAL_BATCH)
            print("Accumulation per GPU:", accumulation)
            print("Optimizer steps:", OPTIMIZER_STEPS)
            print("Learning rate:", LEARNING_RATE)

        # ----------------------------------------------------
        # Data
        # ----------------------------------------------------

        data_start = time.perf_counter()

        samples, fingerprint = load_samples()

        data_seconds = (
            time.perf_counter() - data_start
        )

        if rank == 0:

            print("\n[1] Dataset ready")
            print("Training samples:", len(samples))
            print("Data fingerprint:", fingerprint)

        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

        model_start = time.perf_counter()

        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_PATH),
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).to(device)

        model.config.use_cache = False
        model.train()

        if world_size > 1:

            train_model = DDP(
                model,
                device_ids=[device.index],
                output_device=device.index,
                broadcast_buffers=False,
            )

        else:
            train_model = model

        optimizer = torch.optim.AdamW(
            train_model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            foreach=False,
        )

        optimizer.zero_grad(set_to_none=True)

        synchronize(device)

        model_seconds_local = (
            time.perf_counter() - model_start
        )

        model_seconds = all_reduce_number(
            model_seconds_local,
            device,
            operation="max",
        )

        if rank == 0:

            print("\n[2] Model ready")
            print(
                "Model parameters:",
                sum(p.numel() for p in model.parameters())
            )

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        records = []

        local_global_peak = 0.0

        total_input_tokens = 0
        total_supervised_tokens = 0

        synchronize(device)
        training_start = time.perf_counter()

        if rank == 0:
            print("\n[3] Training starts")

        for step in range(1, OPTIMIZER_STEPS + 1):

            # Each optimizer step uses exactly 8 samples.
            global_start = (step - 1) * GLOBAL_BATCH

            group = samples[
                global_start:
                global_start + GLOBAL_BATCH
            ]

            # Each rank receives a distinct contiguous slice.
            local_start = rank * accumulation

            local_group = group[
                local_start:
                local_start + accumulation
            ]

            local_supervised_tokens = sum(
                x["supervised_tokens"]
                for x in local_group
            )

            local_input_tokens = sum(
                x["input_tokens"]
                for x in local_group
            )

            global_supervised_tokens = all_reduce_number(
                local_supervised_tokens,
                device,
                operation="sum",
            )

            global_input_tokens = all_reduce_number(
                local_input_tokens,
                device,
                operation="sum",
            )

            if global_supervised_tokens <= 0:
                raise RuntimeError(
                    "No supervised tokens in global batch"
                )

            optimizer.zero_grad(set_to_none=True)

            # Equal timing boundary on all GPUs.
            synchronize(device)

            torch.cuda.reset_peak_memory_stats(device)

            step_start = time.perf_counter()

            local_weighted_loss_sum = 0.0

            # ------------------------------------------------
            # Forward / backward
            # ------------------------------------------------

            for micro_index, sample in enumerate(local_group):

                # Skip gradient synchronization until the final
                # micro-batch. This reduces communication.
                context = (
                    train_model.no_sync()
                    if (
                        world_size > 1
                        and micro_index < accumulation - 1
                    )
                    else nullcontext()
                )

                with context:

                    batch = make_batch(sample, device)

                    output = train_model(
                        **batch,
                        use_cache=False,
                    )

                    loss = output.loss

                    if not torch.isfinite(loss).item():
                        raise RuntimeError(
                            f"Non-finite loss at step {step}"
                        )

                    # DDP averages gradients over ranks.
                    # Multiply by world_size to obtain the
                    # correct global token-weighted gradient.
                    weight = (
                        world_size
                        * sample["supervised_tokens"]
                        / global_supervised_tokens
                    )

                    (loss * weight).backward()

                    local_weighted_loss_sum += (
                        loss.detach().item()
                        * sample["supervised_tokens"]
                    )

                del batch, output, loss

            # ------------------------------------------------
            # Gradient clipping / AdamW
            # ------------------------------------------------

            grad_norm = torch.nn.utils.clip_grad_norm_(
                train_model.parameters(),
                max_norm=MAX_GRAD_NORM,
                error_if_nonfinite=True,
            )

            optimizer.step()

            optimizer.zero_grad(set_to_none=True)

            torch.cuda.synchronize(device)

            local_step_seconds = (
                time.perf_counter() - step_start
            )

            local_peak = (
                torch.cuda.max_memory_allocated(device)
                / 1024**3
            )

            local_global_peak = max(
                local_global_peak,
                local_peak
            )

            # ------------------------------------------------
            # Global metrics
            # ------------------------------------------------

            step_seconds = all_reduce_number(
                local_step_seconds,
                device,
                operation="max",
            )

            global_loss_sum = all_reduce_number(
                local_weighted_loss_sum,
                device,
                operation="sum",
            )

            max_gpu_peak = all_reduce_number(
                local_peak,
                device,
                operation="max",
            )

            step_loss = (
                global_loss_sum
                / global_supervised_tokens
            )

            if not math.isfinite(step_loss):
                raise RuntimeError(
                    "Non-finite global loss"
                )

            total_input_tokens += int(
                global_input_tokens
            )

            total_supervised_tokens += int(
                global_supervised_tokens
            )

            if rank == 0:

                records.append({
                    "step": step,
                    "loss": step_loss,
                    "global_input_tokens": int(
                        global_input_tokens
                    ),
                    "global_supervised_tokens": int(
                        global_supervised_tokens
                    ),
                    "gradient_norm": grad_norm.item(),
                    "step_seconds": step_seconds,
                    "max_gpu_peak_gib": max_gpu_peak,
                })

                if step == 1 or step % 5 == 0:

                    print(
                        f"Step {step:3d}/{OPTIMIZER_STEPS} | "
                        f"Loss={step_loss:.4f} | "
                        f"Time={step_seconds:.3f}s | "
                        f"MaxGPU={max_gpu_peak:.3f} GiB"
                    )

        # ----------------------------------------------------
        # Training time
        # ----------------------------------------------------

        synchronize(device)

        local_training_seconds = (
            time.perf_counter() - training_start
        )

        training_seconds = all_reduce_number(
            local_training_seconds,
            device,
            operation="max",
        )

        # Collect individual GPU peak memory.
        local_peak_tensor = torch.tensor(
            [local_global_peak],
            dtype=torch.float64,
            device=device,
        )

        peak_tensors = [
            torch.zeros_like(local_peak_tensor)
            for _ in range(world_size)
        ]

        if world_size > 1:
            dist.all_gather(
                peak_tensors,
                local_peak_tensor
            )
        else:
            peak_tensors[0].copy_(local_peak_tensor)

        per_gpu_peaks = [
            x.item() for x in peak_tensors
        ]

        # Synchronize before end-to-end timer.
        synchronize(device)

        local_runtime_seconds = (
            time.perf_counter() - program_start
        )

        total_runtime_seconds = all_reduce_number(
            local_runtime_seconds,
            device,
            operation="max",
        )

        # ----------------------------------------------------
        # Final report
        # ----------------------------------------------------

        if rank == 0:

            samples_processed = (
                OPTIMIZER_STEPS * GLOBAL_BATCH
            )

            avg_step = (
                training_seconds / OPTIMIZER_STEPS
            )

            samples_per_second = (
                samples_processed / training_seconds
            )

            input_tokens_per_second = (
                total_input_tokens / training_seconds
            )

            supervised_tokens_per_second = (
                total_supervised_tokens / training_seconds
            )

            report = {
                "experiment": "SFT DDP strong scaling",
                "gpu_count": world_size,
                "gpu_model": torch.cuda.get_device_name(device),
                "precision": "float32",
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "seed": SEED,
                "max_sequence_length": MAX_LENGTH,
                "global_batch": GLOBAL_BATCH,
                "micro_batch_per_gpu": 1,
                "accumulation_per_gpu": accumulation,
                "optimizer_steps": OPTIMIZER_STEPS,
                "samples_processed": samples_processed,
                "sample_fingerprint": fingerprint,
                "input_tokens": total_input_tokens,
                "supervised_tokens": total_supervised_tokens,
                "data_seconds_rank0": data_seconds,
                "model_setup_seconds": model_seconds,
                "training_seconds": training_seconds,
                "total_runtime_seconds": total_runtime_seconds,
                "average_step_seconds": avg_step,
                "samples_per_second": samples_per_second,
                "input_tokens_per_second": (
                    input_tokens_per_second
                ),
                "supervised_tokens_per_second": (
                    supervised_tokens_per_second
                ),
                "per_gpu_peak_gib": per_gpu_peaks,
                "global_max_per_gpu_peak_gib": max(
                    per_gpu_peaks
                ),
                "steps": records,
            }

            REPORT_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            # Prevent accidental overwriting.
            with open(
                report_path,
                "x",
                encoding="utf-8",
            ) as f:

                json.dump(
                    report,
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

            print("\n" + "=" * 72)
            print("FINAL TRAINING SUMMARY")
            print("=" * 72)

            print("GPU Count:", world_size)
            print("Optimizer Steps:", OPTIMIZER_STEPS)
            print("Samples Processed:", samples_processed)

            print(
                f"Data Loading (rank 0): "
                f"{data_seconds:.3f}s"
            )

            print(
                f"Model Setup: "
                f"{model_seconds:.3f}s"
            )

            print(
                f"Total Training Time: "
                f"{training_seconds:.3f}s"
            )

            print(
                f"Total Runtime: "
                f"{total_runtime_seconds:.3f}s"
            )

            print(
                f"Average Step Time: "
                f"{avg_step:.3f}s"
            )

            print(
                f"Samples/s: "
                f"{samples_per_second:.2f}"
            )

            print(
                f"Input Tokens/s: "
                f"{input_tokens_per_second:.2f}"
            )

            print(
                f"Supervised Tokens/s: "
                f"{supervised_tokens_per_second:.2f}"
            )

            print("Peak GiB by GPU:", per_gpu_peaks)

            print(
                f"Maximum Per-GPU Peak: "
                f"{max(per_gpu_peaks):.3f} GiB"
            )

            print("Data fingerprint:", fingerprint)
            print("Training Status: SUCCESS")
            print("Report:", report_path)

    finally:

        if distributed():
            dist.destroy_process_group()

        gc.collect()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gpus",
        type=int,
        required=True,
        choices=[1, 2, 4, 8],
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    run(args)


if __name__ == "__main__":
    main()
