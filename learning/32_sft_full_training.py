"""
11.13 - Full Dataset SFT Training

Model: Qwen2.5-0.5B-Instruct
Hardware: 8 x Tesla P100 16GB
Precision: FP32
Distributed training: DDP
Global batch: 64
Epochs: 1
Scheduler: Linear Warmup + Cosine Decay
Gradient Checkpointing: Enabled

Run:
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc_per_node=8 \
learning/32_sft_full_training.py

Resume:
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc_per_node=8 \
learning/32_sft_full_training.py --resume
"""

import argparse
import gc
import hashlib
import json
import math
import mmap
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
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

CHECKPOINT_DIR = ROOT / "checkpoints/sft/full_training"

LATEST_PATH = CHECKPOINT_DIR / "latest.pt"
BEST_PATH = CHECKPOINT_DIR / "best_model.pt"

REPORT_DIR = ROOT / "trl/runs/sft_full_training"
REPORT_PATH = REPORT_DIR / "training_report.json"

SEED = 42

WORLD_SIZE = 8
EPOCHS = 1

GLOBAL_BATCH = 64
MICRO_BATCH = 1
ACCUMULATION = GLOBAL_BATCH // WORLD_SIZE

MAX_LENGTH = 1024

EXPECTED_TRAIN_ROWS = 100939
EXPECTED_VAL_ROWS = 2059

PEAK_LR = 5e-6
MIN_LR = 5e-7

WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

WARMUP_RATIO = 0.03

VALIDATE_EVERY = 250
SAVE_EVERY = 250

STEPS_PER_EPOCH = math.ceil(
    EXPECTED_TRAIN_ROWS / GLOBAL_BATCH
)

TOTAL_STEPS = EPOCHS * STEPS_PER_EPOCH

WARMUP_STEPS = max(
    1,
    round(TOTAL_STEPS * WARMUP_RATIO)
)


# ============================================================
# 2. Distributed utilities
# ============================================================

def setup_ddp():

    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if world_size != WORLD_SIZE:
        raise RuntimeError(
            f"Expected {WORLD_SIZE} GPUs, got {world_size}"
        )

    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)

    return rank, torch.device(
        f"cuda:{local_rank}"
    )


def sync(device):

    torch.cuda.synchronize(device)
    dist.barrier()


def reduce_number(value, device, mode="sum"):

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


def gather_number(value, device):

    tensor = torch.tensor(
        [float(value)],
        dtype=torch.float64,
        device=device
    )

    results = [
        torch.zeros_like(tensor)
        for _ in range(WORLD_SIZE)
    ]

    dist.all_gather(results, tensor)

    return [x.item() for x in results]


# ============================================================
# 3. Indexed JSONL dataset
# ============================================================

class IndexedJSONL:

    def __init__(self, path):

        self.path = Path(path)
        self.offsets = []

        with open(self.path, "rb") as f:

            while True:

                offset = f.tell()
                line = f.readline()

                if not line:
                    break

                if line.strip():
                    self.offsets.append(offset)

        self.file = None
        self.mapping = None

    def __len__(self):
        return len(self.offsets)

    def get(self, index):

        if self.mapping is None:

            self.file = open(self.path, "rb")

            self.mapping = mmap.mmap(
                self.file.fileno(),
                0,
                access=mmap.ACCESS_READ
            )

        self.mapping.seek(self.offsets[index])

        item = json.loads(
            self.mapping.readline()
        )

        ids = item["input_ids"]
        mask = item["attention_mask"]
        labels = item["labels"]

        if not (
            2 <= len(ids) <= MAX_LENGTH
            and len(ids) == len(mask) == len(labels)
        ):
            raise RuntimeError(
                f"Invalid sequence at row {index}"
            )

        supervised = sum(
            x != -100 for x in labels[1:]
        )

        if supervised <= 0:
            raise RuntimeError(
                f"No supervised tokens at row {index}"
            )

        return {
            "index": index,
            "input_ids": ids,
            "attention_mask": mask,
            "labels": labels,
            "input_tokens": len(ids),
            "supervised_tokens": supervised,
        }

    def close(self):

        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None

        if self.file is not None:
            self.file.close()
            self.file = None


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


# ============================================================
# 4. Learning rate scheduler
# ============================================================

def lr_multiplier(step):

    if step < WARMUP_STEPS:

        return max(
            (step + 1) / WARMUP_STEPS,
            MIN_LR / PEAK_LR
        )

    progress = (
        (step - WARMUP_STEPS)
        / max(1, TOTAL_STEPS - WARMUP_STEPS)
    )

    progress = min(1.0, max(0.0, progress))

    cosine = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    min_ratio = MIN_LR / PEAK_LR

    return (
        min_ratio
        + (1.0 - min_ratio) * cosine
    )


# ============================================================
# 5. RNG state
# ============================================================

def get_rng_state():

    return {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state(),
    }


def set_rng_state(state):

    random.setstate(state["python"])

    torch.set_rng_state(
        state["torch_cpu"]
    )

    torch.cuda.set_rng_state(
        state["torch_cuda"]
    )


# ============================================================
# 6. Atomic file saving
# ============================================================

def atomic_torch_save(obj, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(obj, temporary)
    os.replace(temporary, path)


def atomic_json_save(obj, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temporary,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            obj,
            f,
            ensure_ascii=False,
            indent=2
        )

    os.replace(temporary, path)


# ============================================================
# 7. Checkpoint
# ============================================================

def experiment_config():

    return {
        "model": str(MODEL_PATH),
        "train_path": str(TRAIN_PATH),
        "train_file_bytes": TRAIN_PATH.stat().st_size,
        "validation_path": str(VAL_PATH),
        "validation_file_bytes": VAL_PATH.stat().st_size,
        "seed": SEED,
        "world_size": WORLD_SIZE,
        "epochs": EPOCHS,
        "global_batch": GLOBAL_BATCH,
        "max_length": MAX_LENGTH,
        "peak_lr": PEAK_LR,
        "min_lr": MIN_LR,
        "weight_decay": WEIGHT_DECAY,
        "max_grad_norm": MAX_GRAD_NORM,
        "warmup_steps": WARMUP_STEPS,
        "total_steps": TOTAL_STEPS,
        "gradient_checkpointing": True,
    }


def save_full_checkpoint(
    model,
    optimizer,
    scheduler,
    step,
    history,
    validations,
    best_loss,
    best_step,
    counters,
    rank,
    device
):

    # Each rank contributes its own RNG state.
    rng_states = [None] * WORLD_SIZE

    dist.all_gather_object(
        rng_states,
        get_rng_state()
    )

    sync(device)
    start = time.perf_counter()

    if rank == 0:

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "completed_step": step,
            "history": history,
            "validations": validations,
            "best_loss": best_loss,
            "best_step": best_step,
            "counters": counters,
            "rng_states": rng_states,
            "config": experiment_config(),
        }

        atomic_torch_save(
            checkpoint,
            LATEST_PATH
        )

        size_gib = (
            LATEST_PATH.stat().st_size
            / 1024**3
        )

        print(
            f"[Checkpoint] Step={step} | "
            f"Size={size_gib:.3f} GiB | "
            f"Path={LATEST_PATH}",
            flush=True
        )

        del checkpoint

    sync(device)

    elapsed = reduce_number(
        time.perf_counter() - start,
        device,
        mode="max"
    )

    return elapsed


def load_full_checkpoint(
    model,
    optimizer,
    scheduler,
    rank,
    device
):

    checkpoint_metadata = None

    # Load one rank at a time to avoid eight simultaneous
    # multi-GiB checkpoint deserializations in host RAM.
    for loading_rank in range(WORLD_SIZE):

        if rank == loading_rank:

            checkpoint = torch.load(
                LATEST_PATH,
                map_location="cpu",
                weights_only=True
            )

            if checkpoint["config"] != experiment_config():
                raise RuntimeError(
                    "Checkpoint configuration mismatch"
                )

            model.load_state_dict(
                checkpoint["model"],
                strict=True
            )

            optimizer.load_state_dict(
                checkpoint["optimizer"]
            )

            scheduler.load_state_dict(
                checkpoint["scheduler"]
            )

            # Resume exactly from the saved rank-local RNG.
            set_rng_state(
                checkpoint["rng_states"][rank]
            )

            checkpoint_metadata = {
                "completed_step": checkpoint["completed_step"],
                "history": checkpoint["history"],
                "validations": checkpoint["validations"],
                "best_loss": checkpoint["best_loss"],
                "best_step": checkpoint["best_step"],
                "counters": checkpoint["counters"],
            }

            del checkpoint
            gc.collect()

        dist.barrier()

    model.train()

    return checkpoint_metadata


# ============================================================
# 8. Full validation
# ============================================================

@torch.inference_mode()
def validate(model, val_data, rank, device):

    model.eval()

    sync(device)
    start = time.perf_counter()

    local_loss_sum = 0.0
    local_tokens = 0
    local_samples = 0

    for sample_index in range(
        rank,
        len(val_data),
        WORLD_SIZE
    ):

        sample = val_data.get(sample_index)

        batch = to_device(
            sample,
            device
        )

        output = model(
            **batch,
            use_cache=False
        )

        loss = output.loss

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite validation loss"
            )

        tokens = sample["supervised_tokens"]

        local_loss_sum += (
            loss.item() * tokens
        )

        local_tokens += tokens
        local_samples += 1

        del batch, output, loss

    torch.cuda.synchronize(device)

    local_seconds = (
        time.perf_counter() - start
    )

    loss_sum = reduce_number(
        local_loss_sum,
        device
    )

    total_tokens = reduce_number(
        local_tokens,
        device
    )

    total_samples = int(
        reduce_number(
            local_samples,
            device
        )
    )

    elapsed = reduce_number(
        local_seconds,
        device,
        mode="max"
    )

    if total_samples != EXPECTED_VAL_ROWS:
        raise RuntimeError(
            "Validation sample count mismatch"
        )

    mean_loss = loss_sum / total_tokens

    model.train()

    return {
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "samples": total_samples,
        "supervised_tokens": int(total_tokens),
        "seconds": elapsed,
    }


# ============================================================
# 9. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    program_start = time.perf_counter()

    rank, device = setup_ddp()

    train_data = None
    val_data = None

    try:

        if args.resume:

            if not LATEST_PATH.exists():
                raise FileNotFoundError(LATEST_PATH)

        else:

            if (
                LATEST_PATH.exists()
                or REPORT_PATH.exists()
                or BEST_PATH.exists()
            ):
                raise FileExistsError(
                    "Existing training artifacts found. "
                    "Use --resume or archive the previous run."
                )

        random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        if rank == 0:

            print("=" * 72)
            print("11.13 - FULL DATASET SFT TRAINING")
            print("=" * 72)

            print("Resume:", args.resume)
            print("GPU count:", WORLD_SIZE)
            print("Model:", MODEL_PATH)
            print("Global batch:", GLOBAL_BATCH)
            print("Accumulation:", ACCUMULATION)
            print("Epochs:", EPOCHS)
            print("Total optimizer steps:", TOTAL_STEPS)
            print("Warmup steps:", WARMUP_STEPS)
            print("Peak LR:", PEAK_LR)
            print("Minimum LR:", MIN_LR)
            print("Gradient Checkpointing: ENABLED")

        # ----------------------------------------------------
        # Dataset
        # ----------------------------------------------------

        train_data = IndexedJSONL(TRAIN_PATH)
        val_data = IndexedJSONL(VAL_PATH)

        if len(train_data) != EXPECTED_TRAIN_ROWS:
            raise RuntimeError(
                "Training dataset size mismatch"
            )

        if len(val_data) != EXPECTED_VAL_ROWS:
            raise RuntimeError(
                "Validation dataset size mismatch"
            )

        # The same deterministic sample order on all ranks.
        generator = torch.Generator()
        generator.manual_seed(SEED)

        sample_order = torch.randperm(
            len(train_data),
            generator=generator
        ).tolist()

        fingerprint = hashlib.sha256(
            json.dumps(sample_order).encode("utf-8")
        ).hexdigest()

        if rank == 0:

            print("\n[1] Data ready")
            print("Train:", len(train_data))
            print("Validation:", len(val_data))
            print("Sample order SHA256:", fingerprint)

        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_PATH),
            dtype=torch.float32,
            low_cpu_mem_usage=True
        ).to(device)

        model.config.use_cache = False

        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={
                "use_reentrant": False
            }
        )

        if not model.is_gradient_checkpointing:
            raise RuntimeError(
                "Gradient Checkpointing not enabled"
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
            lr=PEAK_LR,
            weight_decay=WEIGHT_DECAY,
            foreach=False
        )

        scheduler = LambdaLR(
            optimizer,
            lr_lambda=lr_multiplier
        )

        optimizer.zero_grad(set_to_none=True)

        # ----------------------------------------------------
        # Initial state / resume
        # ----------------------------------------------------

        history = []
        validations = []

        best_loss = float("inf")
        best_step = -1

        counters = {
            "samples_seen": 0,
            "input_tokens": 0,
            "supervised_tokens": 0,
            "training_seconds": 0.0,
            "validation_seconds": 0.0,
            "checkpoint_seconds": 0.0,
        }

        start_step = 0

        if args.resume:

            saved = load_full_checkpoint(
                model,
                optimizer,
                scheduler,
                rank,
                device
            )

            start_step = saved["completed_step"]
            history = saved["history"]
            validations = saved["validations"]

            best_loss = saved["best_loss"]
            best_step = saved["best_step"]

            counters = saved["counters"]

            if start_step < 0 or start_step > TOTAL_STEPS:
                raise RuntimeError(
                    "Invalid resumed optimizer step"
                )

            if len(history) != start_step:
                raise RuntimeError(
                    "Checkpoint history count mismatch"
                )

            if counters["samples_seen"] != min(
                start_step * GLOBAL_BATCH,
                EXPECTED_TRAIN_ROWS
            ):
                raise RuntimeError(
                    "Checkpoint sample cursor mismatch"
                )

            if rank == 0:
                print(
                    f"\n[Resume] Completed step: {start_step}"
                )
                print(
                    f"[Resume] Samples seen: "
                    f"{counters['samples_seen']}"
                )
                print(
                    f"[Resume] Best loss: {best_loss:.6f}"
                )

        else:

            if rank == 0:
                print("\n[2] Initial validation")

            baseline = validate(
                model,
                val_data,
                rank,
                device
            )

            baseline["step"] = 0
            baseline["samples_seen"] = 0

            validations.append(baseline)

            counters["validation_seconds"] += baseline["seconds"]

            best_loss = baseline["loss"]
            best_step = 0

            if rank == 0:
                print(
                    f"Initial Validation Loss: "
                    f"{baseline['loss']:.6f}"
                )

                print(
                    f"Initial PPL: "
                    f"{baseline['perplexity']:.4f}"
                )

                print(
                    "Best step initially refers to the "
                    "unchanged base model."
                )

        # ----------------------------------------------------
        # Training loop
        # ----------------------------------------------------

        local_peak = 0.0

        if rank == 0:
            print("\n[3] Full training begins", flush=True)

        for step in range(
            start_step + 1,
            TOTAL_STEPS + 1
        ):

            group_start = (
                (step - 1) * GLOBAL_BATCH
            )

            group_indices = sample_order[
                group_start:
                group_start + GLOBAL_BATCH
            ]

            # Rank r handles positions r, r+8, r+16, ...
            local_indices = group_indices[
                rank::WORLD_SIZE
            ]

            # The final global batch has 11 real samples.
            # All ranks must execute the same number of
            # DDP forward/backward calls.
            max_micro = math.ceil(
                len(group_indices) / WORLD_SIZE
            )

            if len(local_indices) == 0:
                raise RuntimeError(
                    "A rank received zero samples"
                )

            real_samples = [
                train_data.get(i)
                for i in local_indices
            ]

            local_tokens = sum(
                x["supervised_tokens"]
                for x in real_samples
            )

            local_input = sum(
                x["input_tokens"]
                for x in real_samples
            )

            global_tokens = reduce_number(
                local_tokens,
                device
            )

            global_input = reduce_number(
                local_input,
                device
            )

            if global_tokens <= 0:
                raise RuntimeError(
                    "No global supervised tokens"
                )

            optimizer.zero_grad(set_to_none=True)

            sync(device)

            step_start = time.perf_counter()

            local_loss_sum = 0.0

            current_lr = optimizer.param_groups[0]["lr"]

            for micro_idx in range(max_micro):

                is_real = micro_idx < len(real_samples)

                if is_real:
                    sample = real_samples[micro_idx]
                else:
                    # Dummy forward/backward, zero contribution.
                    # Used only to keep all DDP ranks aligned.
                    sample = real_samples[0]

                context = (
                    ddp_model.no_sync()
                    if micro_idx < max_micro - 1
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
                            f"Non-finite loss: step={step}, "
                            f"rank={rank}"
                        )

                    if is_real:

                        weight = (
                            WORLD_SIZE
                            * sample["supervised_tokens"]
                            / global_tokens
                        )

                        local_loss_sum += (
                            loss.detach().item()
                            * sample["supervised_tokens"]
                        )

                    else:
                        weight = 0.0

                    try:
                        (loss * weight).backward()

                    except torch.cuda.OutOfMemoryError:

                        print(
                            f"[OOM] rank={rank} "
                            f"step={step} "
                            f"micro={micro_idx} "
                            f"length={sample['input_tokens']} "
                            f"real={is_real}",
                            flush=True
                        )

                        raise

                    del batch, output, loss

            # ----------------------------------------------
            # Optimizer update
            # ----------------------------------------------

            grad_norm = torch.nn.utils.clip_grad_norm_(
                ddp_model.parameters(),
                max_norm=MAX_GRAD_NORM,
                error_if_nonfinite=True
            )

            optimizer.step()
            scheduler.step()

            optimizer.zero_grad(set_to_none=True)

            torch.cuda.synchronize(device)

            local_step_seconds = (
                time.perf_counter() - step_start
            )

            step_seconds = reduce_number(
                local_step_seconds,
                device,
                mode="max"
            )

            global_loss_sum = reduce_number(
                local_loss_sum,
                device
            )

            step_loss = (
                global_loss_sum / global_tokens
            )

            if not math.isfinite(step_loss):
                raise RuntimeError(
                    "Non-finite global training loss"
                )

            counters["training_seconds"] += step_seconds
            counters["samples_seen"] += len(group_indices)
            counters["input_tokens"] += int(global_input)
            counters["supervised_tokens"] += int(global_tokens)

            local_peak = max(
                local_peak,
                torch.cuda.max_memory_allocated(device)
                / 1024**3
            )

            if rank == 0:

                history.append({
                    "step": step,
                    "epoch": 1,
                    "samples_seen": counters["samples_seen"],
                    "loss": step_loss,
                    "lr": current_lr,
                    "next_lr": optimizer.param_groups[0]["lr"],
                    "input_tokens": int(global_input),
                    "supervised_tokens": int(global_tokens),
                    "grad_norm": grad_norm.item(),
                    "step_seconds": step_seconds,
                })

                if (
                    step == 1
                    or step % 25 == 0
                    or step == TOTAL_STEPS
                ):

                    print(
                        f"Step {step:4d}/{TOTAL_STEPS} | "
                        f"Samples={counters['samples_seen']:6d} | "
                        f"Loss={step_loss:.4f} | "
                        f"LR={current_lr:.2e} | "
                        f"Time={step_seconds:.2f}s",
                        flush=True
                    )

            # ----------------------------------------------
            # Validation
            # ----------------------------------------------

            do_validation = (
                step % VALIDATE_EVERY == 0
                or step == TOTAL_STEPS
            )

            if do_validation:

                result = validate(
                    model,
                    val_data,
                    rank,
                    device
                )

                result["step"] = step
                result["samples_seen"] = counters["samples_seen"]

                counters["validation_seconds"] += result["seconds"]

                validations.append(result)

                if rank == 0:

                    print(
                        f"[Validation] Step={step} | "
                        f"Loss={result['loss']:.6f} | "
                        f"PPL={result['perplexity']:.4f} | "
                        f"Time={result['seconds']:.2f}s",
                        flush=True
                    )

                    if result["loss"] < best_loss:

                        best_loss = result["loss"]
                        best_step = step

                        atomic_torch_save(
                            model.state_dict(),
                            BEST_PATH
                        )

                        print(
                            f"[Best Model] Step={step} | "
                            f"Loss={best_loss:.6f}",
                            flush=True
                        )

                # Share updated best metadata.
                best_info = [best_loss, best_step]

                dist.broadcast_object_list(
                    best_info,
                    src=0
                )

                best_loss, best_step = best_info

                sync(device)

            # ----------------------------------------------
            # Full checkpoint
            # ----------------------------------------------

            do_save = (
                step % SAVE_EVERY == 0
                or step == TOTAL_STEPS
            )

            if do_save:

                elapsed = save_full_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    history=history,
                    validations=validations,
                    best_loss=best_loss,
                    best_step=best_step,
                    counters=counters,
                    rank=rank,
                    device=device
                )

                counters["checkpoint_seconds"] += elapsed

            # ----------------------------------------------
            # Progress report
            # ----------------------------------------------

            if rank == 0 and (
                do_validation
                or do_save
            ):

                progress_report = {
                    "status": "running",
                    "completed_steps": step,
                    "total_steps": TOTAL_STEPS,
                    "samples_seen": counters["samples_seen"],
                    "best_validation_loss": best_loss,
                    "best_step": best_step,
                    "counters": counters,
                    "history": history,
                    "validations": validations,
                    "config": experiment_config(),
                }

                atomic_json_save(
                    progress_report,
                    REPORT_PATH
                )

        # ----------------------------------------------------
        # Final performance summary
        # ----------------------------------------------------

        sync(device)

        per_gpu_peaks = gather_number(
            local_peak,
            device
        )

        local_runtime = (
            time.perf_counter() - program_start
        )

        runtime = reduce_number(
            local_runtime,
            device,
            mode="max"
        )

        if rank == 0:

            if counters["samples_seen"] != EXPECTED_TRAIN_ROWS:
                raise RuntimeError(
                    "Full epoch sample count mismatch"
                )

            training_seconds = counters["training_seconds"]

            final_report = {
                "status": "completed",
                "completed_steps": TOTAL_STEPS,
                "epochs_completed": EPOCHS,
                "samples_seen": counters["samples_seen"],
                "best_validation_loss": best_loss,
                "best_step": best_step,
                "final_validation_loss": validations[-1]["loss"],
                "counters": counters,
                "total_runtime_seconds": runtime,
                "average_step_seconds": (
                    training_seconds / TOTAL_STEPS
                ),
                "samples_per_second": (
                    EXPECTED_TRAIN_ROWS / training_seconds
                ),
                "input_tokens_per_second": (
                    counters["input_tokens"] / training_seconds
                ),
                "supervised_tokens_per_second": (
                    counters["supervised_tokens"]
                    / training_seconds
                ),
                "per_gpu_peak_gib": per_gpu_peaks,
                "max_per_gpu_peak_gib": max(per_gpu_peaks),
                "latest_checkpoint": str(LATEST_PATH),
                "best_model": (
                    str(BEST_PATH)
                    if BEST_PATH.exists()
                    else None
                ),
                "history": history,
                "validations": validations,
                "config": experiment_config(),
                "sample_order_sha256": fingerprint,
            }

            atomic_json_save(
                final_report,
                REPORT_PATH
            )

            print("\n" + "=" * 72)
            print("FINAL FULL SFT TRAINING SUMMARY")
            print("=" * 72)

            print("Epochs:", EPOCHS)
            print("Optimizer Steps:", TOTAL_STEPS)
            print("Samples Processed:", counters["samples_seen"])

            print(
                f"Best Validation Loss: {best_loss:.6f}"
            )

            print("Best Step:", best_step)

            print(
                f"Final Validation Loss: "
                f"{validations[-1]['loss']:.6f}"
            )

            print(
                f"Training Time: "
                f"{training_seconds:.2f}s"
            )

            print(
                f"Validation Time: "
                f"{counters['validation_seconds']:.2f}s"
            )

            print(
                f"Checkpoint Time: "
                f"{counters['checkpoint_seconds']:.2f}s"
            )

            print(
                f"Total Runtime (this launch): "
                f"{runtime:.2f}s"
            )

            print(
                f"Samples/s: "
                f"{EXPECTED_TRAIN_ROWS / training_seconds:.2f}"
            )

            print(
                f"Input Tokens/s: "
                f"{counters['input_tokens'] / training_seconds:.2f}"
            )

            print(
                f"Supervised Tokens/s: "
                f"{counters['supervised_tokens'] / training_seconds:.2f}"
            )

            print(
                f"Peak Per-GPU Allocated: "
                f"{max(per_gpu_peaks):.3f} GiB"
            )

            print("Latest Checkpoint:", LATEST_PATH)
            print("Best Model:", BEST_PATH)
            print("Report:", REPORT_PATH)

            print("Training Status: SUCCESS")

    finally:

        if train_data is not None:
            train_data.close()

        if val_data is not None:
            val_data.close()

        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
