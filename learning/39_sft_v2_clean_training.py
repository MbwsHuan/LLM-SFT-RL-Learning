
"""
39 - SFT V2-Clean Full Training
=================================

Model:
    Qwen2.5-0.5B-Instruct, initialized from BASE

Dataset:
    filtered_v2/train_filtered.jsonl       100610
    filtered_v2/validation_filtered.jsonl    2059

Training:
    8 x Tesla P100 16GB
    FP32
    1 microbatch / GPU
    8 gradient accumulation steps
    Global batch size = 64
    Maximum sequence length = 1024
    1 epoch, 1573 optimizer updates
    Peak LR = 5e-6, warmup 3%, cosine decay
    Answer-only token-weighted causal LM loss

Important:
    No duplicate padding for the final global batch.
    Correct DDP gradient scaling by global supervised tokens.
    All DDP ranks participate in backward on each microstep.
    Validation is distributed across all GPUs.
    Checkpoints and logs use V2-only directories.

Run:
    torchrun --standalone --nproc_per_node=8 \
        learning/39_sft_v2_clean_training.py
"""

import argparse
import contextlib
import gc
import json
import math
import os
import random
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path.home() / "Levi"

MODEL_PATH = ROOT / "models/Qwen2.5-0.5B-Instruct"

DATA_DIR = (
    ROOT
    / "datasets/align_anything_zh/processed/filtered_v2"
)

TRAIN_PATH = DATA_DIR / "train_filtered.jsonl"
VALID_PATH = DATA_DIR / "validation_filtered.jsonl"
MANIFEST_PATH = DATA_DIR / "curation_manifest.json"

CHECKPOINT_DIR = (
    ROOT / "checkpoints/sft/v2_clean_training"
)

RUN_DIR = ROOT / "trl/runs/sft_v2_clean_training"

LATEST_PATH = CHECKPOINT_DIR / "latest.pt"
BEST_PATH = CHECKPOINT_DIR / "best_model.pt"

METRICS_PATH = RUN_DIR / "training_metrics.jsonl"
REPORT_PATH = RUN_DIR / "training_report.json"
SUMMARY_PATH = RUN_DIR / "training_summary.txt"

EXPECTED_TRAIN_ROWS = 100610
EXPECTED_VALID_ROWS = 2059

WORLD_SIZE_EXPECTED = 8
MICRO_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8
GLOBAL_BATCH_SIZE = (
    WORLD_SIZE_EXPECTED
    * MICRO_BATCH_SIZE
    * GRAD_ACCUM_STEPS
)

MAX_LENGTH = 1024
EPOCHS = 1

PEAK_LR = 5e-6
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8
MAX_GRAD_NORM = 1.0

SEED = 42
EVAL_EVERY_STEPS = 500
SAVE_EVERY_STEPS = 500
LOG_EVERY_STEPS = 25

DTYPE = torch.float32


# ============================================================
# 2. Distributed utilities
# ============================================================

def setup_distributed():
    required = ("RANK", "LOCAL_RANK", "WORLD_SIZE")

    for name in required:
        if name not in os.environ:
            raise RuntimeError(
                f"Missing {name}. Use torchrun."
            )

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    if world_size != WORLD_SIZE_EXPECTED:
        raise RuntimeError(
            f"Expected {WORLD_SIZE_EXPECTED} processes, "
            f"got {world_size}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    if torch.cuda.device_count() < WORLD_SIZE_EXPECTED:
        raise RuntimeError(
            "Need eight visible CUDA devices"
        )

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(hours=3),
    )

    device = torch.device("cuda", local_rank)

    return rank, local_rank, world_size, device


def is_main(rank):
    return rank == 0


def barrier():
    dist.barrier()


def allreduce_sum(value, device):
    tensor = torch.tensor(
        float(value),
        device=device,
        dtype=torch.float64,
    )
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item())


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. Indexed JSONL dataset
# ============================================================

class IndexedJSONL:
    """
    Build byte offsets, then randomly access JSONL records.

    Avoid loading all token lists into CPU memory.
    The file is opened separately by each process.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.offsets = []

        if not self.path.is_file():
            raise FileNotFoundError(self.path)

        with open(self.path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()

                if not line:
                    break

                if not line.strip():
                    raise ValueError(
                        f"Blank JSONL line at offset {offset}"
                    )

                self.offsets.append(offset)

        self.handle = open(self.path, "rb")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        self.handle.seek(self.offsets[index])
        line = self.handle.readline()
        return json.loads(line)

    def close(self):
        self.handle.close()


def validate_record(obj, split, index):
    try:
        ids = obj["input_ids"]
        labels = obj["labels"]
        mask = obj["attention_mask"]
    except KeyError as exc:
        raise ValueError(
            f"{split} row {index}: missing {exc}"
        ) from exc

    if not all(
        isinstance(x, list)
        for x in (ids, labels, mask)
    ):
        raise ValueError(
            f"{split} row {index}: invalid field types"
        )

    if not (
        2 <= len(ids) <= MAX_LENGTH
        and len(ids) == len(labels) == len(mask)
    ):
        raise ValueError(
            f"{split} row {index}: invalid length"
        )

    if any(x != 1 for x in mask):
        raise ValueError(
            f"{split} row {index}: unsupported attention mask"
        )

    if any(
        y != -100 and y != x
        for x, y in zip(ids, labels)
    ):
        raise ValueError(
            f"{split} row {index}: labels mismatch"
        )

    supervised = sum(
        y != -100 for y in labels[1:]
    )

    if supervised == 0:
        raise ValueError(
            f"{split} row {index}: no supervised tokens"
        )

    return supervised


def to_device(obj, device):
    ids = torch.tensor(
        [obj["input_ids"]],
        dtype=torch.long,
        device=device,
    )

    mask = torch.tensor(
        [obj["attention_mask"]],
        dtype=torch.long,
        device=device,
    )

    labels = torch.tensor(
        obj["labels"][1:],
        dtype=torch.long,
        device=device,
    )

    return ids, mask, labels


# ============================================================
# 4. Check dataset manifest and output paths
# ============================================================

def verify_manifest():
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(MANIFEST_PATH)

    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)

    if manifest["v2_train_rows"] != EXPECTED_TRAIN_ROWS:
        raise RuntimeError(
            "V2 train row count does not match expectation"
        )

    if manifest["v2_validation_rows"] != EXPECTED_VALID_ROWS:
        raise RuntimeError(
            "V2 validation row count mismatch"
        )

    if manifest["train_val_shared_prompt_count"] != 0:
        raise RuntimeError(
            "Train-validation shared prompts detected"
        )

    if manifest["test_used_for_filtering"]:
        raise RuntimeError(
            "Test was used for filtering: abort"
        )

    if not manifest["validation_preserved"]:
        raise RuntimeError(
            "Original validation set was modified"
        )

    return manifest


def create_output_directories(rank):
    if is_main(rank):
        if CHECKPOINT_DIR.exists():
            raise FileExistsError(
                f"Checkpoint directory exists: "
                f"{CHECKPOINT_DIR}"
            )

        if RUN_DIR.exists():
            existing = [
                p for p in RUN_DIR.iterdir()
                if p.name != "console.log"
            ]

            if existing:
                raise FileExistsError(
                    f"Existing experiment outputs: "
                    f"{existing}"
                )

        CHECKPOINT_DIR.mkdir(
            parents=True,
            exist_ok=False,
        )

        RUN_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        METRICS_PATH.touch(exist_ok=False)

    barrier()


def append_metrics(payload):
    with open(
        METRICS_PATH,
        "a",
        encoding="utf-8",
    ) as f:
        f.write(
            json.dumps(payload, ensure_ascii=False)
            + "\n"
        )
        f.flush()


# ============================================================
# 5. Model, optimizer and scheduler
# ============================================================

def create_model(device, local_rank):
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=DTYPE,
        low_cpu_mem_usage=True,
    )

    model.config.use_cache = False

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        }
    )

    model = model.to(device)

    ddp = DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
        find_unused_parameters=False,
    )

    return ddp


def lr_multiplier(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return float(step + 1) / float(warmup_steps)

    decay_steps = max(
        total_steps - warmup_steps,
        1,
    )

    progress = min(
        max(
            (step - warmup_steps) / decay_steps,
            0.0,
        ),
        1.0,
    )

    return 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )


def create_optimizer_scheduler(model, total_steps):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=PEAK_LR,
        betas=(ADAM_BETA1, ADAM_BETA2),
        eps=ADAM_EPS,
        weight_decay=WEIGHT_DECAY,
    )

    warmup_steps = max(
        1,
        math.ceil(
            total_steps * WARMUP_RATIO
        ),
    )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: lr_multiplier(
            step,
            total_steps,
            warmup_steps,
        ),
    )

    return optimizer, scheduler, warmup_steps


# ============================================================
# 6. Distributed validation
# ============================================================

@torch.inference_mode()
def evaluate(
    ddp,
    dataset,
    rank,
    world_size,
    device,
    step,
):
    model = ddp.module

    # Use the underlying model, not DDP forward.
    # Each GPU evaluates a disjoint subset.
    model.eval()

    torch.cuda.synchronize(device)
    start = time.perf_counter()

    local_nll = 0.0
    local_correct = 0
    local_tokens = 0
    local_samples = 0

    for index in range(rank, len(dataset), world_size):
        obj = dataset[index]
        count = validate_record(
            obj, "validation", index
        )

        ids, mask, target = to_device(obj, device)

        outputs = model(
            input_ids=ids,
            attention_mask=mask,
            use_cache=False,
        )

        logits = outputs.logits[0, :-1, :].float()

        loss_sum = F.cross_entropy(
            logits,
            target,
            ignore_index=-100,
            reduction="sum",
        )

        valid = target != -100

        correct = (
            (logits.argmax(dim=-1) == target)
            & valid
        ).sum()

        local_nll += float(loss_sum.item())
        local_correct += int(correct.item())
        local_tokens += count
        local_samples += 1

        del ids, mask, target
        del outputs, logits, loss_sum
        del valid, correct

    stats = torch.tensor(
        [
            local_nll,
            local_correct,
            local_tokens,
            local_samples,
        ],
        dtype=torch.float64,
        device=device,
    )

    dist.all_reduce(
        stats,
        op=dist.ReduceOp.SUM,
    )

    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start

    nll_sum = float(stats[0].item())
    correct = int(stats[1].item())
    tokens = int(stats[2].item())
    samples = int(stats[3].item())

    if samples != EXPECTED_VALID_ROWS:
        raise RuntimeError(
            f"Validation samples: {samples}"
        )

    loss = nll_sum / tokens

    result = {
        "step": step,
        "samples": samples,
        "supervised_tokens": tokens,
        "nll_sum": nll_sum,
        "loss": loss,
        "perplexity": math.exp(loss),
        "token_accuracy": correct / tokens,
        "duration_seconds": seconds,
    }

    model.train()
    return result


# ============================================================
# 7. Atomic checkpoint saves
# ============================================================

def atomic_torch_save(payload, path):
    temp_path = path.with_name(
        path.name + ".tmp"
    )

    torch.save(payload, temp_path)
    os.replace(temp_path, path)


def save_best_model(ddp, step, loss, rank):
    if not is_main(rank):
        return 0.0

    start = time.perf_counter()

    # The 37th experiment expects a plain state_dict.
    atomic_torch_save(
        ddp.module.state_dict(),
        BEST_PATH,
    )

    elapsed = time.perf_counter() - start

    print(
        f"[BEST] step={step} "
        f"validation_loss={loss:.6f} "
        f"save={elapsed:.2f}s",
        flush=True,
    )

    return elapsed


def save_latest(
    ddp,
    optimizer,
    scheduler,
    step,
    best_loss,
    config,
    rank,
):
    if not is_main(rank):
        return 0.0

    start = time.perf_counter()

    payload = {
        "experiment": 39,
        "step": step,
        "model": ddp.module.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_validation_loss": best_loss,
        "config": config,
        "torch_cpu_rng": torch.get_rng_state(),
        "torch_cuda_rng": torch.cuda.get_rng_state(),
    }

    atomic_torch_save(
        payload,
        LATEST_PATH,
    )

    elapsed = time.perf_counter() - start

    print(
        f"[CHECKPOINT] latest step={step}, "
        f"time={elapsed:.2f}s",
        flush=True,
    )

    return elapsed


# ============================================================
# 8. Exact global-batch training
# ============================================================

def train_one_step(
    ddp,
    optimizer,
    scheduler,
    dataset,
    batch_indices,
    rank,
    world_size,
    device,
):
    """
    Example for 8 GPUs / 8 accumulation slots:

        slot 0: global positions 0..7
        slot 1: global positions 8..15
        ...
        slot 7: global positions 56..63

    Final global batch has only 2 real records:
        GPU 0: one real sample
        GPU 1: one real sample
        GPU 2..7: zero real samples

    All ranks still execute all 8 backward calls.
    Dummy calls carry zero gradient.
    """

    local_items = []
    local_supervised = 0

    for micro in range(GRAD_ACCUM_STEPS):
        position = micro * world_size + rank

        if position < len(batch_indices):
            dataset_index = batch_indices[position]
            obj = dataset[dataset_index]

            count = validate_record(
                obj,
                "train",
                dataset_index,
            )

            local_items.append((obj, count))
            local_supervised += count
        else:
            local_items.append((None, 0))

    global_supervised = int(
        allreduce_sum(local_supervised, device)
    )

    if global_supervised <= 0:
        raise RuntimeError(
            "Global batch contains no supervision"
        )

    optimizer.zero_grad(set_to_none=True)

    local_nll = 0.0

    for micro, (obj, count) in enumerate(local_items):
        # Every rank must execute an identical number
        # of DDP forward/backward calls.
        is_dummy = obj is None

        if is_dummy:
            # A real input is used only for graph traversal.
            # Its loss is multiplied by zero.
            obj = dataset[0]

        ids, mask, target = to_device(obj, device)

        sync_now = micro == GRAD_ACCUM_STEPS - 1

        sync_context = (
            contextlib.nullcontext()
            if sync_now
            else ddp.no_sync()
        )

        with sync_context:
            outputs = ddp(
                input_ids=ids,
                attention_mask=mask,
                use_cache=False,
            )

            logits = outputs.logits[0, :-1, :].float()

            if is_dummy:
                # Zero gradient, but DDP graph remains valid.
                loss_sum = logits.sum() * 0.0
            else:
                loss_sum = F.cross_entropy(
                    logits,
                    target,
                    ignore_index=-100,
                    reduction="sum",
                )

                local_nll += float(
                    loss_sum.detach().item()
                )

            # DDP averages gradients across GPUs.
            # Multiply by world_size to obtain:
            #
            # sum(all supervised token losses)
            # --------------------------------
            # global supervised token count
            #
            scaled_loss = (
                loss_sum
                * world_size
                / global_supervised
            )

            scaled_loss.backward()

        del ids, mask, target
        del outputs, logits, loss_sum, scaled_loss

    grad_norm = torch.nn.utils.clip_grad_norm_(
        ddp.module.parameters(),
        max_norm=MAX_GRAD_NORM,
    )

    lr_used = optimizer.param_groups[0]["lr"]

    optimizer.step()
    scheduler.step()

    # Aggregate the numerator for exact global loss.
    global_nll = allreduce_sum(local_nll, device)
    train_loss = global_nll / global_supervised

    return {
        "train_loss": train_loss,
        "global_supervised_tokens": global_supervised,
        "global_samples": len(batch_indices),
        "lr": lr_used,
        "grad_norm": float(grad_norm.item()),
    }


# ============================================================
# 9. Main training
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--eval-every",
        type=int,
        default=EVAL_EVERY_STEPS,
    )

    parser.add_argument(
        "--save-every",
        type=int,
        default=SAVE_EVERY_STEPS,
    )

    args = parser.parse_args()

    if args.eval_every <= 0 or args.save_every <= 0:
        parser.error(
            "Evaluation and save intervals must be positive"
        )

    rank, local_rank, world_size, device = (
        setup_distributed()
    )

    total_start = time.perf_counter()

    try:
        set_seed(SEED)

        manifest = verify_manifest()
        create_output_directories(rank)

        if is_main(rank):
            print("=" * 78)
            print("39 - SFT V2-CLEAN FULL TRAINING")
            print("=" * 78)
            print("Model:", MODEL_PATH)
            print("Dataset:", DATA_DIR)
            print("GPUs:", world_size)
            print("Precision:", DTYPE)
            print("Global batch:", GLOBAL_BATCH_SIZE)
            print("Gradient accumulation:", GRAD_ACCUM_STEPS)
            print("Peak LR:", PEAK_LR)
            print("No V1 checkpoint is loaded")
            print("=" * 78, flush=True)

        train_dataset = IndexedJSONL(TRAIN_PATH)
        valid_dataset = IndexedJSONL(VALID_PATH)

        train_rows = len(train_dataset)
        valid_rows = len(valid_dataset)

        if train_rows != EXPECTED_TRAIN_ROWS:
            raise RuntimeError(
                f"Train rows mismatch: {train_rows}"
            )

        if valid_rows != EXPECTED_VALID_ROWS:
            raise RuntimeError(
                f"Validation rows mismatch: {valid_rows}"
            )

        total_steps = math.ceil(
            train_rows / GLOBAL_BATCH_SIZE
        )

        final_batch_size = (
            train_rows
            - (total_steps - 1) * GLOBAL_BATCH_SIZE
        )

        config = {
            "experiment": 39,
            "base_model": str(MODEL_PATH),
            "train_path": str(TRAIN_PATH),
            "validation_path": str(VALID_PATH),
            "train_rows": train_rows,
            "validation_rows": valid_rows,
            "world_size": world_size,
            "micro_batch_size": MICRO_BATCH_SIZE,
            "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
            "global_batch_size": GLOBAL_BATCH_SIZE,
            "final_global_batch_size": final_batch_size,
            "total_steps": total_steps,
            "epochs": EPOCHS,
            "max_length": MAX_LENGTH,
            "dtype": "float32",
            "peak_lr": PEAK_LR,
            "warmup_ratio": WARMUP_RATIO,
            "weight_decay": WEIGHT_DECAY,
            "adam_betas": [ADAM_BETA1, ADAM_BETA2],
            "adam_eps": ADAM_EPS,
            "max_grad_norm": MAX_GRAD_NORM,
            "seed": SEED,
            "evaluation_interval": args.eval_every,
            "checkpoint_interval": args.save_every,
            "gradient_checkpointing": True,
            "loss": "answer_only_global_token_weighted",
            "test_used_for_training": False,
        }

        if is_main(rank):
            print(
                f"Train rows: {train_rows:,}\n"
                f"Validation rows: {valid_rows:,}\n"
                f"Optimizer steps: {total_steps:,}\n"
                f"Final batch: {final_batch_size}",
                flush=True,
            )

        load_start = time.perf_counter()

        ddp = create_model(device, local_rank)

        optimizer, scheduler, warmup_steps = (
            create_optimizer_scheduler(
                ddp,
                total_steps,
            )
        )

        config["warmup_steps"] = warmup_steps

        torch.cuda.synchronize(device)
        model_load_seconds = (
            time.perf_counter() - load_start
        )

        if is_main(rank):
            print(
                f"Model loaded in {model_load_seconds:.2f}s"
            )
            print(
                f"Warmup steps: {warmup_steps}",
                flush=True,
            )

        torch.cuda.reset_peak_memory_stats(device)

        validation_history = []
        best_loss = float("inf")
        best_step = None

        total_validation_seconds = 0.0
        total_checkpoint_seconds = 0.0

        global_supervised_tokens = 0
        global_input_samples = 0

        # --------------------------------------------
        # Initial validation: Base before V2 training
        # --------------------------------------------

        initial = evaluate(
            ddp,
            valid_dataset,
            rank,
            world_size,
            device,
            step=0,
        )

        total_validation_seconds += (
            initial["duration_seconds"]
        )

        validation_history.append(initial)

        best_loss = initial["loss"]
        best_step = 0

        if is_main(rank):
            print(
                f"[VAL] step=0 "
                f"loss={initial['loss']:.6f} "
                f"ppl={initial['perplexity']:.6f} "
                f"accuracy={initial['token_accuracy']:.4%} "
                f"time={initial['duration_seconds']:.2f}s",
                flush=True,
            )

            append_metrics({
                "type": "validation",
                **initial,
            })

        barrier()

        # --------------------------------------------
        # Deterministic global shuffle
        # --------------------------------------------

        generator = torch.Generator()
        generator.manual_seed(SEED)

        permutation = torch.randperm(
            train_rows,
            generator=generator,
        ).tolist()

        train_start = time.perf_counter()
        last_log_time = train_start

        last_step_metrics = None
        best_model_saved = False

        # --------------------------------------------
        # One full epoch
        # --------------------------------------------

        for step in range(1, total_steps + 1):
            step_start = time.perf_counter()

            lo = (step - 1) * GLOBAL_BATCH_SIZE
            hi = min(
                step * GLOBAL_BATCH_SIZE,
                train_rows,
            )

            batch_indices = permutation[lo:hi]

            metrics = train_one_step(
                ddp,
                optimizer,
                scheduler,
                train_dataset,
                batch_indices,
                rank,
                world_size,
                device,
            )

            torch.cuda.synchronize(device)
            step_seconds = (
                time.perf_counter() - step_start
            )

            metrics["step"] = step
            metrics["step_seconds"] = step_seconds

            last_step_metrics = metrics

            global_supervised_tokens += (
                metrics["global_supervised_tokens"]
            )

            global_input_samples += (
                metrics["global_samples"]
            )

            if is_main(rank):
                append_metrics({
                    "type": "train",
                    **metrics,
                })

                if (
                    step == 1
                    or step % LOG_EVERY_STEPS == 0
                    or step == total_steps
                ):
                    print(
                        f"[TRAIN] "
                        f"step={step}/{total_steps} "
                        f"loss={metrics['train_loss']:.6f} "
                        f"lr={metrics['lr']:.3e} "
                        f"samples={metrics['global_samples']} "
                        f"tokens={metrics['global_supervised_tokens']} "
                        f"step_time={step_seconds:.2f}s "
                        f"peak_gpu="
                        f"{torch.cuda.max_memory_allocated(device) / 1024**3:.3f}GiB",
                        flush=True,
                    )

            # ----------------------------------------
            # Validation
            # ----------------------------------------

            do_eval = (
                step % args.eval_every == 0
                or step == total_steps
            )

            if do_eval:
                result = evaluate(
                    ddp,
                    valid_dataset,
                    rank,
                    world_size,
                    device,
                    step,
                )

                total_validation_seconds += (
                    result["duration_seconds"]
                )

                validation_history.append(result)

                if is_main(rank):
                    print(
                        f"[VAL] step={step} "
                        f"loss={result['loss']:.6f} "
                        f"ppl={result['perplexity']:.6f} "
                        f"accuracy={result['token_accuracy']:.4%} "
                        f"time={result['duration_seconds']:.2f}s",
                        flush=True,
                    )

                    append_metrics({
                        "type": "validation",
                        **result,
                    })

                if result["loss"] < best_loss:
                    best_loss = result["loss"]
                    best_step = step

                    save_seconds = save_best_model(
                        ddp,
                        step,
                        best_loss,
                        rank,
                    )

                    if is_main(rank):
                        total_checkpoint_seconds += (
                            save_seconds
                        )

                    best_model_saved = True

                barrier()

            # ----------------------------------------
            # Full-state checkpoint
            # ----------------------------------------

            do_save = (
                step % args.save_every == 0
                or step == total_steps
            )

            if do_save:
                save_seconds = save_latest(
                    ddp,
                    optimizer,
                    scheduler,
                    step,
                    best_loss,
                    config,
                    rank,
                )

                if is_main(rank):
                    total_checkpoint_seconds += (
                        save_seconds
                    )

                barrier()

        torch.cuda.synchronize(device)

        train_loop_seconds = (
            time.perf_counter() - train_start
        )

        if global_input_samples != train_rows:
            raise RuntimeError(
                f"Seen {global_input_samples} samples, "
                f"expected {train_rows}"
            )

        # A model better than the initial Base
        # should have been saved by validation.
        if not best_model_saved:
            if is_main(rank):
                print(
                    "[WARNING] No validation improvement "
                    "over the initial Base."
                )
                # Save final model for inspection.
                save_seconds = save_best_model(
                    ddp,
                    total_steps,
                    best_loss,
                    rank,
                )
                total_checkpoint_seconds += save_seconds

            best_step = total_steps

        barrier()

        peak_gpu_gib = (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        )

        all_peaks = [None] * world_size
        dist.all_gather_object(
            all_peaks,
            peak_gpu_gib,
        )

        torch.cuda.synchronize(device)
        total_runtime = (
            time.perf_counter() - total_start
        )

        report = {
            "experiment": 39,
            "status": "completed",
            "config": config,
            "v2_manifest": manifest,
            "initial_validation": initial,
            "validation_history": validation_history,
            "best_validation_loss": best_loss,
            "best_step": best_step,
            "final_step": total_steps,
            "last_train_metrics": last_step_metrics,
            "samples_seen": global_input_samples,
            "supervised_tokens_seen": (
                global_supervised_tokens
            ),
            "model_load_seconds": model_load_seconds,
            "train_loop_seconds_including_eval_and_save": (
                train_loop_seconds
            ),
            "validation_seconds": (
                total_validation_seconds
            ),
            "rank0_checkpoint_seconds": (
                total_checkpoint_seconds
            ),
            "total_runtime_seconds": total_runtime,
            "average_samples_per_second": (
                train_rows / train_loop_seconds
            ),
            "average_supervised_tokens_per_second": (
                global_supervised_tokens
                / train_loop_seconds
            ),
            "gpu_peak_allocated_gib_each_rank": all_peaks,
            "gpu_peak_allocated_gib_max": max(all_peaks),
            "checkpoint_latest": str(LATEST_PATH),
            "checkpoint_best": str(BEST_PATH),
        }

        if is_main(rank):
            with open(
                REPORT_PATH,
                "x",
                encoding="utf-8",
            ) as f:
                json.dump(
                    report,
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

            summary = [
                "=" * 78,
                "39 - SFT V2-CLEAN TRAINING SUMMARY",
                "=" * 78,
                "",
                f"Train samples: {train_rows}",
                f"Validation samples: {valid_rows}",
                f"Optimizer steps: {total_steps}",
                f"Final global batch: {final_batch_size}",
                f"Warmup steps: {warmup_steps}",
                "",
                f"Initial Validation Loss: "
                f"{initial['loss']:.6f}",
                f"Best Validation Loss: "
                f"{best_loss:.6f}",
                f"Best Step: {best_step}",
                f"Loss Reduction: "
                f"{(initial['loss'] - best_loss) / initial['loss'] * 100:.4f}%",
                "",
                f"Samples seen: {global_input_samples}",
                f"Supervised tokens seen: "
                f"{global_supervised_tokens}",
                f"Model load: {model_load_seconds:.2f}s",
                f"Training loop incl. evaluation/saves: "
                f"{train_loop_seconds:.2f}s",
                f"All validation: "
                f"{total_validation_seconds:.2f}s",
                f"Rank0 checkpoints: "
                f"{total_checkpoint_seconds:.2f}s",
                f"Total runtime: {total_runtime:.2f}s",
                f"Maximum GPU allocated: "
                f"{max(all_peaks):.3f}GiB",
                "",
                f"Best: {BEST_PATH}",
                f"Latest: {LATEST_PATH}",
                f"Report: {REPORT_PATH}",
                "Status: SUCCESS",
            ]

            text = "\n".join(summary) + "\n"

            with open(
                SUMMARY_PATH,
                "x",
                encoding="utf-8",
            ) as f:
                f.write(text)

            print("\n" + text, flush=True)

        barrier()

        train_dataset.close()
        valid_dataset.close()

        del optimizer, scheduler, ddp
        gc.collect()
        torch.cuda.empty_cache()

    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
