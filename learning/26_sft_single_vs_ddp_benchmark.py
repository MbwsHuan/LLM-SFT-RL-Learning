"""
11.8 - Single GPU vs Two-GPU DDP Benchmark

Single GPU:
CUDA_VISIBLE_DEVICES=0 python -u \
learning/26_sft_single_vs_ddp_benchmark.py --mode single

Two-GPU DDP:
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone \
--nproc_per_node=2 \
learning/26_sft_single_vs_ddp_benchmark.py --mode ddp

Both modes:
- Same 400 samples and global sample order
- Global effective batch = 8
- FP32 full-parameter SFT
- Correct supervised-token weighted gradients
- 50 optimizer steps
- Training and total wall-clock time recorded
"""

import argparse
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


ROOT = Path("~/Levi").expanduser()

MODEL_PATH = ROOT / "models/Qwen2.5-0.5B-Instruct"

TRAIN_PATH = (
    ROOT / "datasets/align_anything_zh"
    / "processed/filtered/train_filtered.jsonl"
)

REPORT_DIR = ROOT / "trl/runs"

SEED = 42

STEPS = 50
GLOBAL_BATCH = 8
MAX_LENGTH = 512

LR = 5e-6
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0


# ============================================================
# 1. Distributed utilities
# ============================================================

def is_distributed():
    return (
        dist.is_available()
        and dist.is_initialized()
    )


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    if is_distributed():
        dist.barrier()


def reduce_scalar(value, device, operation="sum"):

    value_tensor = torch.tensor(
        [value],
        dtype=torch.float64,
        device=device
    )

    if is_distributed():
        op = (
            dist.ReduceOp.MAX
            if operation == "max"
            else dist.ReduceOp.SUM
        )

        dist.all_reduce(value_tensor, op=op)

    return value_tensor.item()


# ============================================================
# 2. Deterministic data selection
# ============================================================

def load_fixed_samples():

    eligible = []

    with open(TRAIN_PATH, encoding="utf-8") as f:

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
                x != -100 for x in labels[1:]
            )

            if valid_tokens <= 0:
                continue

            eligible.append({
                "dataset_index": index,
                "input_ids": ids,
                "attention_mask": mask,
                "labels": labels,
                "valid_tokens": valid_tokens,
                "input_tokens": len(ids),
            })

            if len(eligible) >= 1000:
                break

    required = STEPS * GLOBAL_BATCH

    if len(eligible) < required:
        raise RuntimeError("Insufficient eligible samples")

    rng = random.Random(SEED)
    rng.shuffle(eligible)

    return eligible[:required]


# ============================================================
# 3. Build one micro batch
# ============================================================

def make_batch(sample, device):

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


# ============================================================
# 4. Training benchmark
# ============================================================

def run_benchmark(args):

    program_start = time.perf_counter()

    distributed = args.mode == "ddp"

    if distributed:

        dist.init_process_group(backend="nccl")

        world_size = dist.get_world_size()
        rank = dist.get_rank()

        local_rank = int(os.environ["LOCAL_RANK"])

        if world_size != 2:
            raise RuntimeError("DDP benchmark requires 2 GPUs")

        torch.cuda.set_device(local_rank)

        device = torch.device(
            f"cuda:{local_rank}"
        )

    else:

        world_size = 1
        rank = 0

        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    try:

        if GLOBAL_BATCH % world_size != 0:
            raise RuntimeError(
                "Global batch must divide world size"
            )

        accumulation = GLOBAL_BATCH // world_size

        if rank == 0:

            report_name = (
                "day8_benchmark_single.json"
                if args.mode == "single"
                else "day8_benchmark_ddp2.json"
            )

            report_path = REPORT_DIR / report_name

            if report_path.exists():
                raise FileExistsError(
                    f"Report already exists: {report_path}"
                )

        else:
            report_path = None

        # Independent report-existence check on all ranks
        # avoids leaving another DDP process waiting.
        report_exists = (
            REPORT_DIR / (
                "day8_benchmark_single.json"
                if args.mode == "single"
                else "day8_benchmark_ddp2.json"
            )
        ).exists()

        if report_exists:
            raise FileExistsError(
                "Benchmark report already exists. "
                "Refusing to overwrite."
            )

        random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        if rank == 0:
            print("=" * 70)
            print("11.8 - Single vs DDP Benchmark")
            print("=" * 70)
            print("Mode:", args.mode)
            print("World size:", world_size)
            print("GPU:", torch.cuda.get_device_name(device))
            print("Global batch:", GLOBAL_BATCH)
            print("Accumulation:", accumulation)
            print("Optimizer steps:", STEPS)
            print("Learning rate:", LR)

        # ----------------------------------------------------
        # Data
        # ----------------------------------------------------

        samples = load_fixed_samples()

        if rank == 0:
            print("\n[1] Data prepared")
            print("Total samples:", len(samples))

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

        if distributed:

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
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            foreach=False
        )

        optimizer.zero_grad(set_to_none=True)

        # ----------------------------------------------------
        # Training timer
        # ----------------------------------------------------

        sync()

        training_start = time.perf_counter()

        records = []

        global_max_gpu_peak = 0.0
        total_input_tokens = 0
        total_supervised_tokens = 0
        total_samples = 0

        if rank == 0:
            print("\n[2] Training")

        # ----------------------------------------------------
        # Optimizer steps
        # ----------------------------------------------------

        for step in range(1, STEPS + 1):

            group_start = (step - 1) * GLOBAL_BATCH

            global_group = samples[
                group_start:
                group_start + GLOBAL_BATCH
            ]

            # Deterministic rank partition:
            # Rank 0 gets first half, rank 1 second half.
            local_start = rank * accumulation

            local_group = global_group[
                local_start:
                local_start + accumulation
            ]

            local_supervised_tokens = sum(
                item["valid_tokens"]
                for item in local_group
            )

            local_input_tokens = sum(
                item["input_tokens"]
                for item in local_group
            )

            global_supervised_tokens = reduce_scalar(
                local_supervised_tokens,
                device,
                operation="sum"
            )

            global_input_tokens = reduce_scalar(
                local_input_tokens,
                device,
                operation="sum"
            )

            if global_supervised_tokens <= 0:
                raise RuntimeError(
                    "No supervised tokens"
                )

            optimizer.zero_grad(set_to_none=True)

            sync()
            torch.cuda.reset_peak_memory_stats(device)

            step_start = time.perf_counter()

            local_loss_sum = 0.0

            # ----------------------------------------------
            # Forward / Backward
            # ----------------------------------------------

            for micro_index, sample in enumerate(local_group):

                # DDP communication only on final backward.
                context = (
                    train_model.no_sync()
                    if (
                        distributed
                        and micro_index < accumulation - 1
                    )
                    else nullcontext()
                )

                with context:

                    batch = make_batch(
                        sample,
                        device
                    )

                    output = train_model(
                        **batch,
                        use_cache=False
                    )

                    loss = output.loss

                    if not torch.isfinite(loss).item():
                        raise RuntimeError(
                            f"Non-finite loss at step {step}"
                        )

                    # DDP averages gradients over ranks.
                    # Compensate with world_size to obtain
                    # global token-weighted gradient.
                    weight = (
                        world_size
                        * sample["valid_tokens"]
                        / global_supervised_tokens
                    )

                    (loss * weight).backward()

                    local_loss_sum += (
                        loss.detach().item()
                        * sample["valid_tokens"]
                    )

                del output, loss, batch

            # ----------------------------------------------
            # Gradient clipping / optimizer step
            # ----------------------------------------------

            grad_norm = torch.nn.utils.clip_grad_norm_(
                train_model.parameters(),
                max_norm=MAX_GRAD_NORM,
                error_if_nonfinite=True
            )

            optimizer.step()

            optimizer.zero_grad(set_to_none=True)

            torch.cuda.synchronize(device)

            local_step_time = (
                time.perf_counter() - step_start
            )

            local_peak = (
                torch.cuda.max_memory_allocated(device)
                / 1024**3
            )

            # ----------------------------------------------
            # Global measurements
            # ----------------------------------------------

            global_step_time = reduce_scalar(
                local_step_time,
                device,
                operation="max"
            )

            global_loss_sum = reduce_scalar(
                local_loss_sum,
                device,
                operation="sum"
            )

            global_gpu_peak = reduce_scalar(
                local_peak,
                device,
                operation="max"
            )

            step_loss = (
                global_loss_sum
                / global_supervised_tokens
            )

            if not math.isfinite(step_loss):
                raise RuntimeError(
                    "Non-finite global loss"
                )

            global_max_gpu_peak = max(
                global_max_gpu_peak,
                global_gpu_peak
            )

            total_samples += len(global_group)

            total_input_tokens += int(
                global_input_tokens
            )

            total_supervised_tokens += int(
                global_supervised_tokens
            )

            if rank == 0:

                record = {
                    "step": step,
                    "loss": step_loss,
                    "global_supervised_tokens": int(
                        global_supervised_tokens
                    ),
                    "global_input_tokens": int(
                        global_input_tokens
                    ),
                    "grad_norm": grad_norm.item(),
                    "step_seconds": global_step_time,
                    "max_per_gpu_peak_gib": (
                        global_gpu_peak
                    )
                }

                records.append(record)

                if step == 1 or step % 5 == 0:

                    print(
                        f"Step {step:3d}/{STEPS} | "
                        f"Loss={step_loss:.4f} | "
                        f"Time={global_step_time:.3f}s | "
                        f"MaxGPU={global_gpu_peak:.3f} GiB"
                    )

        # ----------------------------------------------------
        # Training elapsed
        # ----------------------------------------------------

        sync()

        local_training_seconds = (
            time.perf_counter() - training_start
        )

        training_seconds = reduce_scalar(
            local_training_seconds,
            device,
            operation="max"
        )

        # Full runtime includes setup and training.
        sync()

        local_total_runtime = (
            time.perf_counter() - program_start
        )

        total_runtime = reduce_scalar(
            local_total_runtime,
            device,
            operation="max"
        )

        if rank == 0:

            average_step_time = (
                training_seconds / STEPS
            )

            samples_per_second = (
                total_samples / training_seconds
            )

            input_tokens_per_second = (
                total_input_tokens / training_seconds
            )

            supervised_tokens_per_second = (
                total_supervised_tokens
                / training_seconds
            )

            summary = {
                "mode": args.mode,
                "world_size": world_size,
                "model": str(MODEL_PATH),
                "seed": SEED,
                "learning_rate": LR,
                "dtype": "float32",
                "max_sequence_length": MAX_LENGTH,
                "global_batch": GLOBAL_BATCH,
                "accumulation_steps_per_gpu": (
                    accumulation
                ),
                "optimizer_steps": STEPS,
                "samples_processed": total_samples,
                "input_tokens": total_input_tokens,
                "supervised_tokens": (
                    total_supervised_tokens
                ),
                "training_seconds": training_seconds,
                "total_runtime_seconds": total_runtime,
                "average_step_seconds": (
                    average_step_time
                ),
                "samples_per_second": (
                    samples_per_second
                ),
                "input_tokens_per_second": (
                    input_tokens_per_second
                ),
                "supervised_tokens_per_second": (
                    supervised_tokens_per_second
                ),
                "global_max_per_gpu_peak_gib": (
                    global_max_gpu_peak
                ),
                "steps": records
            }

            REPORT_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            with open(
                report_path,
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    summary,
                    f,
                    indent=2,
                    ensure_ascii=False
                )

            print("\n" + "=" * 70)
            print("FINAL TRAINING SUMMARY")
            print("=" * 70)

            print("Mode:", args.mode)
            print("GPU Count:", world_size)
            print("Optimizer Steps:", STEPS)
            print("Samples Processed:", total_samples)

            print(
                f"Total Training Time: "
                f"{training_seconds:.3f} seconds"
            )

            print(
                f"Total Runtime: "
                f"{total_runtime:.3f} seconds"
            )

            print(
                f"Average Step Time: "
                f"{average_step_time:.3f} seconds"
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

            print(
                f"Maximum Per-GPU Peak: "
                f"{global_max_gpu_peak:.3f} GiB"
            )

            print("Training Status: SUCCESS")
            print("Report:", report_path)

    finally:

        if distributed and dist.is_initialized():
            dist.destroy_process_group()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        required=True,
        choices=["single", "ddp"]
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    run_benchmark(args)


if __name__ == "__main__":
    main()
