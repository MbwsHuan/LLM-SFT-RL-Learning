"""
11.7 - Two-GPU DDP SFT Smoke Test

Run:
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone \
  --nproc_per_node=2 learning/25_sft_ddp_smoke_test.py
"""

import os
import json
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

REPORT_PATH = ROOT / "trl/runs/day8_ddp_2gpu_smoke.json"

SEED = 42
MAX_LENGTH = 512

WORLD_SIZE_EXPECTED = 2
STEPS = 10

MICRO_BATCH = 1
ACCUMULATION = 4

LR = 5e-6
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0


def setup():
    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if world_size != WORLD_SIZE_EXPECTED:
        raise RuntimeError(
            f"Expected {WORLD_SIZE_EXPECTED} GPUs, got {world_size}"
        )

    return rank, world_size, device


def load_samples():
    """
    Select the same 80 short samples in every process.
    This is a smoke-test subset, not full-dataset training.
    """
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

            count = sum(
                x != -100 for x in labels[1:]
            )

            if count <= 0:
                continue

            eligible.append({
                "index": index,
                "input_ids": ids,
                "attention_mask": mask,
                "labels": labels,
                "valid_tokens": count,
            })

            if len(eligible) >= 1000:
                break

    if len(eligible) < STEPS * ACCUMULATION * 2:
        raise RuntimeError("Insufficient eligible samples")

    rng = random.Random(SEED)
    rng.shuffle(eligible)

    return eligible[:STEPS * ACCUMULATION * 2]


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


def main():
    rank, world_size, device = setup()

    try:
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        if rank == 0:
            if REPORT_PATH.exists():
                raise FileExistsError(
                    f"Report already exists: {REPORT_PATH}"
                )
            print("=" * 70)
            print("11.7 - Two-GPU DDP SFT Smoke Test")
            print("=" * 70)
            print("World size:", world_size)
            print("Learning rate:", LR)

        # Load identical sample ordering in every process.
        samples = load_samples()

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

        records = []
        total_samples = 0

        global_peak = 0.0

        dist.barrier()

        for step in range(1, STEPS + 1):

            # Global group contains 8 samples.
            start = (step - 1) * ACCUMULATION * world_size

            group = samples[
                start:start + ACCUMULATION * world_size
            ]

            # Each rank receives 4 distinct samples.
            local_start = rank * ACCUMULATION

            local_samples = group[
                local_start:local_start + ACCUMULATION
            ]

            local_tokens = sum(
                x["valid_tokens"] for x in local_samples
            )

            token_tensor = torch.tensor(
                [local_tokens],
                dtype=torch.float64,
                device=device
            )

            # Get global supervised-token count.
            dist.all_reduce(
                token_tensor,
                op=dist.ReduceOp.SUM
            )

            global_tokens = token_tensor.item()

            if global_tokens <= 0:
                raise RuntimeError("Empty supervision group")

            optimizer.zero_grad(set_to_none=True)

            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

            start_time = time.perf_counter()

            local_weighted_loss = 0.0

            for micro_index, sample in enumerate(local_samples):

                batch = make_batch(sample, device)

                # Avoid synchronization for first 3 micro-batches.
                # DDP synchronizes on the final backward.
                context = (
                    ddp_model.no_sync()
                    if micro_index < ACCUMULATION - 1
                    else nullcontext()
                )

                with context:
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
                    # Multiply by world_size to recover
                    # the correct global token-weighted gradient.
                    weight = (
                        world_size
                        * sample["valid_tokens"]
                        / global_tokens
                    )

                    (loss * weight).backward()

                    local_weighted_loss += (
                        loss.detach().item()
                        * sample["valid_tokens"]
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

            elapsed = time.perf_counter() - start_time

            local_peak = (
                torch.cuda.max_memory_allocated(device)
                / 1024**3
            )

            # Aggregate loss and memory across GPUs.
            metrics = torch.tensor(
                [
                    local_weighted_loss,
                    float(elapsed),
                    float(local_peak)
                ],
                device=device,
                dtype=torch.float64
            )

            loss_sum = metrics[0].clone()
            dist.all_reduce(
                loss_sum,
                op=dist.ReduceOp.SUM
            )

            max_time = metrics[1].clone()
            dist.all_reduce(
                max_time,
                op=dist.ReduceOp.MAX
            )

            max_peak = metrics[2].clone()
            dist.all_reduce(
                max_peak,
                op=dist.ReduceOp.MAX
            )

            global_loss = (
                loss_sum.item() / global_tokens
            )

            global_peak = max(
                global_peak,
                max_peak.item()
            )

            total_samples += len(group)

            record = {
                "step": step,
                "global_samples": len(group),
                "global_supervised_tokens": global_tokens,
                "loss": global_loss,
                "grad_norm": grad_norm.item(),
                "step_seconds": max_time.item(),
                "max_gpu_peak_gib": max_peak.item()
            }

            if rank == 0:
                records.append(record)

                print(
                    f"Step {step:2d}/{STEPS} | "
                    f"Loss={global_loss:.6f} | "
                    f"GradNorm={grad_norm.item():.3f} | "
                    f"Time={max_time.item():.2f}s | "
                    f"MaxGPU={max_peak.item():.3f} GiB"
                )

        dist.barrier()

        if rank == 0:
            REPORT_PATH.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            report = {
                "stage": "11.7",
                "world_size": world_size,
                "micro_batch_per_gpu": MICRO_BATCH,
                "accumulation_steps": ACCUMULATION,
                "global_effective_batch": (
                    MICRO_BATCH * ACCUMULATION * world_size
                ),
                "learning_rate": LR,
                "max_sequence_length": MAX_LENGTH,
                "optimizer_steps": STEPS,
                "samples_processed": total_samples,
                "global_peak_gib": global_peak,
                "steps": records
            }

            with open(
                REPORT_PATH,
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(
                    report,
                    f,
                    indent=2,
                    ensure_ascii=False
                )

            print("\nDDP training completed.")
            print("Optimizer steps:", STEPS)
            print("Samples processed:", total_samples)
            print("Global maximum per-GPU peak:", global_peak)
            print("Report:", REPORT_PATH)

    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
