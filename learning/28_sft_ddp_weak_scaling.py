"""
11.10 - SFT DDP Weak Scaling Benchmark

GPU counts: 1, 2, 4, 8
Steps: 50
Per-GPU micro batch: 1
Per-GPU accumulation: 8
Per-GPU samples: 400

Global effective batch:
    1 GPU -> 8
    2 GPU -> 16
    4 GPU -> 32
    8 GPU -> 64

All training reports are saved under ~/Levi/trl/runs.
No model checkpoints are created.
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
    ROOT
    / "datasets/align_anything_zh"
    / "processed/filtered/train_filtered.jsonl"
)

REPORT_DIR = ROOT / "trl/runs"

SEED = 42

STEPS = 50
PER_GPU_ACCUMULATION = 8
MICRO_BATCH = 1

MAX_GPUS = 8
MAX_LENGTH = 512

LEARNING_RATE = 5e-6
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

# Identical candidate pool across configurations.
CANDIDATE_POOL = 5000

SAMPLES_PER_GPU = STEPS * PER_GPU_ACCUMULATION
MAX_TOTAL_SAMPLES = MAX_GPUS * SAMPLES_PER_GPU


# ============================================================
# 2. Distributed utilities
# ============================================================

def is_ddp():
    return dist.is_available() and dist.is_initialized()


def initialize(gpu_count):

    if gpu_count == 1:
        torch.cuda.set_device(0)
        return 0, torch.device("cuda:0")

    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if world_size != gpu_count:
        raise RuntimeError(
            f"World size mismatch: {world_size} != {gpu_count}"
        )

    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)

    return rank, torch.device(f"cuda:{local_rank}")


def sync(device):

    torch.cuda.synchronize(device)

    if is_ddp():
        dist.barrier()


def reduce_number(value, device, mode="sum"):

    tensor = torch.tensor(
        [float(value)],
        dtype=torch.float64,
        device=device
    )

    if is_ddp():

        operation = (
            dist.ReduceOp.MAX
            if mode == "max"
            else dist.ReduceOp.SUM
        )

        dist.all_reduce(tensor, op=operation)

    return tensor.item()


def gather_numbers(value, gpu_count, device):

    tensor = torch.tensor(
        [float(value)],
        dtype=torch.float64,
        device=device
    )

    if gpu_count == 1:
        return [tensor.item()]

    result = [
        torch.zeros_like(tensor)
        for _ in range(gpu_count)
    ]

    dist.all_gather(result, tensor)

    return [x.item() for x in result]


# ============================================================
# 3. Dataset preparation
# ============================================================

def load_samples():

    eligible = []

    with open(
        TRAIN_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        for dataset_index, line in enumerate(f):

            item = json.loads(line)

            ids = item["input_ids"]
            labels = item["labels"]
            mask = item["attention_mask"]

            if not (
                2 <= len(ids) <= MAX_LENGTH
                and len(ids) == len(labels) == len(mask)
            ):
                continue

            supervised_tokens = sum(
                label != -100
                for label in labels[1:]
            )

            if supervised_tokens <= 0:
                continue

            eligible.append({
                "index": dataset_index,
                "input_ids": ids,
                "attention_mask": mask,
                "labels": labels,
                "input_tokens": len(ids),
                "supervised_tokens": supervised_tokens
            })

            if len(eligible) >= CANDIDATE_POOL:
                break

    if len(eligible) < MAX_TOTAL_SAMPLES:
        raise RuntimeError(
            f"Need {MAX_TOTAL_SAMPLES} eligible samples, "
            f"but only found {len(eligible)}"
        )

    rng = random.Random(SEED)
    rng.shuffle(eligible)

    selected = eligible[:MAX_TOTAL_SAMPLES]

    # Divide samples into eight fixed lanes.
    # Rank 0 always uses lane 0, regardless of GPU count.
    lanes = []

    for rank in range(MAX_GPUS):

        begin = rank * SAMPLES_PER_GPU
        end = begin + SAMPLES_PER_GPU

        lane = selected[begin:end]
        lanes.append(lane)

    indices = [
        [item["index"] for item in lane]
        for lane in lanes
    ]

    fingerprint = hashlib.sha256(
        json.dumps(indices).encode("utf-8")
    ).hexdigest()

    return lanes, fingerprint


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
# 4. Benchmark
# ============================================================

def benchmark(args):

    program_start = time.perf_counter()

    gpu_count = args.gpus

    if gpu_count not in (1, 2, 4, 8):
        raise ValueError("GPU count must be 1/2/4/8")

    rank, device = initialize(gpu_count)

    report_path = (
        REPORT_DIR
        / f"ddp_weak_scaling_{gpu_count}gpu.json"
    )

    try:

        # Protect experiment history.
        exists = report_path.exists()

        if exists:
            raise FileExistsError(
                f"Report already exists: {report_path}"
            )

        random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        if rank == 0:

            print("=" * 72)
            print("11.10 - SFT DDP Weak Scaling")
            print("=" * 72)

            print("GPUs:", gpu_count)
            print("Global effective batch:",
                  gpu_count * PER_GPU_ACCUMULATION)
            print("Per-GPU accumulation:", PER_GPU_ACCUMULATION)
            print("Optimizer steps:", STEPS)
            print("Samples per GPU:", SAMPLES_PER_GPU)
            print("Learning rate:", LEARNING_RATE)

        # ----------------------------------------------------
        # Data loading
        # ----------------------------------------------------

        data_start = time.perf_counter()

        lanes, fingerprint = load_samples()

        local_lane = lanes[rank]

        data_seconds = (
            time.perf_counter() - data_start
        )

        if rank == 0:
            print("\n[1] Dataset loaded")
            print("Fingerprint:", fingerprint)
            print(
                "Total global samples:",
                gpu_count * SAMPLES_PER_GPU
            )

        # ----------------------------------------------------
        # Model initialization
        # ----------------------------------------------------

        model_start = time.perf_counter()

        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_PATH),
            dtype=torch.float32,
            low_cpu_mem_usage=True
        ).to(device)

        model.config.use_cache = False
        model.train()

        if gpu_count > 1:

            train_model = DDP(
                model,
                device_ids=[device.index],
                output_device=device.index,
                broadcast_buffers=False
            )

        else:
            train_model = model

        optimizer = torch.optim.AdamW(
            train_model.parameters(),
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            foreach=False
        )

        optimizer.zero_grad(set_to_none=True)

        sync(device)

        model_seconds = reduce_number(
            time.perf_counter() - model_start,
            device,
            mode="max"
        )

        if rank == 0:
            print("\n[2] Model initialized")
            print(
                "Parameters:",
                sum(p.numel() for p in model.parameters())
            )

        # ----------------------------------------------------
        # Training
        # ----------------------------------------------------

        records = []

        total_local_input_tokens = 0
        total_local_supervised_tokens = 0

        max_local_memory = 0.0

        sync(device)

        training_start = time.perf_counter()

        if rank == 0:
            print("\n[3] Training starts")

        for step in range(1, STEPS + 1):

            begin = (
                (step - 1) * PER_GPU_ACCUMULATION
            )

            end = begin + PER_GPU_ACCUMULATION

            local_group = local_lane[begin:end]

            local_tokens = sum(
                item["supervised_tokens"]
                for item in local_group
            )

            local_input_tokens = sum(
                item["input_tokens"]
                for item in local_group
            )

            global_tokens = reduce_number(
                local_tokens,
                device,
                mode="sum"
            )

            global_input_tokens = reduce_number(
                local_input_tokens,
                device,
                mode="sum"
            )

            if global_tokens <= 0:
                raise RuntimeError(
                    "No global supervised tokens"
                )

            optimizer.zero_grad(set_to_none=True)

            sync(device)
            torch.cuda.reset_peak_memory_stats(device)

            start = time.perf_counter()

            local_loss_sum = 0.0

            # ----------------------------------------------
            # Gradient accumulation
            # ----------------------------------------------

            for micro_index, sample in enumerate(local_group):

                context = (
                    train_model.no_sync()
                    if (
                        gpu_count > 1
                        and micro_index < PER_GPU_ACCUMULATION - 1
                    )
                    else nullcontext()
                )

                with context:

                    batch = make_batch(sample, device)

                    output = train_model(
                        **batch,
                        use_cache=False
                    )

                    loss = output.loss

                    if not torch.isfinite(loss).item():
                        raise RuntimeError(
                            f"Non-finite loss at step {step}"
                        )

                    # DDP averages gradients across processes.
                    # Multiply by GPU count to recover the
                    # globally token-weighted mean gradient.
                    weight = (
                        gpu_count
                        * sample["supervised_tokens"]
                        / global_tokens
                    )

                    (loss * weight).backward()

                    local_loss_sum += (
                        loss.detach().item()
                        * sample["supervised_tokens"]
                    )

                del batch, output, loss

            # ----------------------------------------------
            # Gradient clipping and AdamW update
            # ----------------------------------------------

            grad_norm = torch.nn.utils.clip_grad_norm_(
                train_model.parameters(),
                max_norm=MAX_GRAD_NORM,
                error_if_nonfinite=True
            )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            torch.cuda.synchronize(device)

            local_step_seconds = (
                time.perf_counter() - start
            )

            local_peak = (
                torch.cuda.max_memory_allocated(device)
                / 1024**3
            )

            max_local_memory = max(
                max_local_memory,
                local_peak
            )

            total_local_input_tokens += local_input_tokens

            total_local_supervised_tokens += local_tokens

            # ----------------------------------------------
            # Global step metrics
            # ----------------------------------------------

            step_seconds = reduce_number(
                local_step_seconds,
                device,
                mode="max"
            )

            global_loss_sum = reduce_number(
                local_loss_sum,
                device,
                mode="sum"
            )

            max_step_memory = reduce_number(
                local_peak,
                device,
                mode="max"
            )

            global_loss = (
                global_loss_sum / global_tokens
            )

            if not math.isfinite(global_loss):
                raise RuntimeError("Non-finite global loss")

            if rank == 0:

                records.append({
                    "step": step,
                    "loss": global_loss,
                    "global_input_tokens": int(
                        global_input_tokens
                    ),
                    "global_supervised_tokens": int(
                        global_tokens
                    ),
                    "gradient_norm": grad_norm.item(),
                    "step_seconds": step_seconds,
                    "max_gpu_peak_gib": max_step_memory
                })

                if step == 1 or step % 5 == 0:

                    print(
                        f"Step {step:3d}/{STEPS} | "
                        f"Loss={global_loss:.4f} | "
                        f"Time={step_seconds:.3f}s | "
                        f"MaxGPU={max_step_memory:.3f} GiB"
                    )

        # ----------------------------------------------------
        # Aggregate timing
        # ----------------------------------------------------

        sync(device)

        local_train_time = (
            time.perf_counter() - training_start
        )

        training_seconds = reduce_number(
            local_train_time,
            device,
            mode="max"
        )

        per_gpu_memory = gather_numbers(
            max_local_memory,
            gpu_count,
            device
        )

        per_gpu_input_tokens = gather_numbers(
            total_local_input_tokens,
            gpu_count,
            device
        )

        per_gpu_supervised_tokens = gather_numbers(
            total_local_supervised_tokens,
            gpu_count,
            device
        )

        sync(device)

        local_runtime = (
            time.perf_counter() - program_start
        )

        total_runtime = reduce_number(
            local_runtime,
            device,
            mode="max"
        )

        # ----------------------------------------------------
        # Final report
        # ----------------------------------------------------

        if rank == 0:

            global_samples = (
                gpu_count * SAMPLES_PER_GPU
            )

            global_input_tokens = int(
                sum(per_gpu_input_tokens)
            )

            global_supervised_tokens = int(
                sum(per_gpu_supervised_tokens)
            )

            sample_throughput = (
                global_samples / training_seconds
            )

            input_throughput = (
                global_input_tokens / training_seconds
            )

            supervised_throughput = (
                global_supervised_tokens / training_seconds
            )

            report = {
                "experiment": "SFT DDP weak scaling",
                "gpu_count": gpu_count,
                "gpu_name": torch.cuda.get_device_name(device),
                "precision": "float32",
                "seed": SEED,
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "global_batch": (
                    gpu_count * PER_GPU_ACCUMULATION
                ),
                "micro_batch_per_gpu": MICRO_BATCH,
                "accumulation_per_gpu": (
                    PER_GPU_ACCUMULATION
                ),
                "optimizer_steps": STEPS,
                "samples_per_gpu": SAMPLES_PER_GPU,
                "samples_processed": global_samples,
                "max_sequence_length": MAX_LENGTH,
                "data_fingerprint": fingerprint,
                "per_gpu_input_tokens": per_gpu_input_tokens,
                "per_gpu_supervised_tokens": (
                    per_gpu_supervised_tokens
                ),
                "input_tokens": global_input_tokens,
                "supervised_tokens": (
                    global_supervised_tokens
                ),
                "data_seconds_rank0": data_seconds,
                "model_setup_seconds": model_seconds,
                "training_seconds": training_seconds,
                "total_runtime_seconds": total_runtime,
                "average_step_seconds": (
                    training_seconds / STEPS
                ),
                "samples_per_second": sample_throughput,
                "input_tokens_per_second": input_throughput,
                "supervised_tokens_per_second": (
                    supervised_throughput
                ),
                "per_gpu_peak_gib": per_gpu_memory,
                "max_per_gpu_peak_gib": max(
                    per_gpu_memory
                ),
                "steps": records
            }

            REPORT_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            # Never overwrite a historical experiment.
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

            print("GPU Count:", gpu_count)
            print("Global Batch:", gpu_count * PER_GPU_ACCUMULATION)
            print("Optimizer Steps:", STEPS)
            print("Samples Processed:", global_samples)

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
                f"{total_runtime:.3f}s"
            )

            print(
                f"Average Step Time: "
                f"{training_seconds / STEPS:.3f}s"
            )

            print(
                f"Samples/s: "
                f"{sample_throughput:.3f}"
            )

            print(
                f"Input Tokens/s: "
                f"{input_throughput:.3f}"
            )

            print(
                f"Supervised Tokens/s: "
                f"{supervised_throughput:.3f}"
            )

            print(
                "Per-GPU Peak GiB:",
                per_gpu_memory
            )

            print(
                f"Maximum Per-GPU Peak: "
                f"{max(per_gpu_memory):.3f} GiB"
            )

            print("Training Status: SUCCESS")
            print("Report:", report_path)

    finally:

        if is_ddp():
            dist.destroy_process_group()

        gc.collect()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--gpus",
        required=True,
        type=int,
        choices=[1, 2, 4, 8]
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    benchmark(args)


if __name__ == "__main__":
    main()
