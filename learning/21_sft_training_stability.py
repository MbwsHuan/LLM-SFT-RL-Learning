"""
Day 8 - Section 11.3
Real-data SFT training stability benchmark.

50 optimizer steps using 400 real training samples.
Does not modify previous experiment files.
"""

import gc
import json
import mmap
import random
import time
from collections import deque
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# 1. Configuration
# ============================================================

MODEL_PATH = Path(
    "~/Levi/models/Qwen2.5-0.5B-Instruct"
).expanduser()

TRAIN_PATH = Path(
    "~/Levi/datasets/align_anything_zh/"
    "processed/filtered/train_filtered.jsonl"
).expanduser()

REPORT_PATH = Path(
    "~/Levi/trl/runs/day8_sft_stability.json"
).expanduser()

SEED = 42

MAX_LENGTH = 1024

MICRO_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
MAX_OPTIMIZER_STEPS = 50

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

MOVING_AVERAGE_WINDOW = 10


# ============================================================
# 2. Dataset
# ============================================================

class SFTDataset(Dataset):

    def __init__(self, path):

        self.path = str(path)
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
        self.mm = None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):

        if self.mm is None:

            self.file = open(self.path, "rb")

            self.mm = mmap.mmap(
                self.file.fileno(),
                0,
                access=mmap.ACCESS_READ
            )

        self.mm.seek(self.offsets[index])

        item = json.loads(self.mm.readline())

        ids = item["input_ids"]
        labels = item["labels"]
        attention_mask = item["attention_mask"]

        if not (
            len(ids) == len(labels) == len(attention_mask)
        ):
            raise ValueError("Inconsistent tensor lengths.")

        if not 2 <= len(ids) <= MAX_LENGTH:
            raise ValueError("Invalid sequence length.")

        if any(x != 1 for x in attention_mask):
            raise ValueError("Unexpected pre-existing padding.")

        # Causal LM shifts labels internally.
        supervised_tokens = sum(
            x != -100 for x in labels[1:]
        )

        if supervised_tokens == 0:
            raise ValueError("No valid supervision tokens.")

        return {
            "input_ids": ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "supervised_tokens": supervised_tokens,
            "dataset_index": index,
        }

    def __del__(self):

        mm = getattr(self, "mm", None)
        f = getattr(self, "file", None)

        if mm is not None:
            mm.close()

        if f is not None:
            f.close()


# ============================================================
# 3. Convert one sample into GPU tensors
# ============================================================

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
# 4. Main
# ============================================================

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda:0")

    print("=" * 70)
    print("Day 8 / 11.3 - SFT Training Stability Test")
    print("=" * 70)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH)
    )

    print("Pad token ID:", tokenizer.pad_token_id)

    # --------------------------------------------------------
    # 4.1 DataLoader
    # --------------------------------------------------------

    dataset = SFTDataset(TRAIN_PATH)

    print("\n[1] Dataset")
    print("Train samples:", len(dataset))

    generator = torch.Generator().manual_seed(SEED)

    # Each group contains 8 samples.
    # The GPU still processes 1 sample at a time.
    loader = DataLoader(
        dataset,
        batch_size=GRADIENT_ACCUMULATION_STEPS,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda items: items,
        generator=generator,
        drop_last=False
    )

    # --------------------------------------------------------
    # 4.2 Model
    # --------------------------------------------------------

    print("\n[2] Loading Model")

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.float32,
        low_cpu_mem_usage=True
    ).to(device)

    model.train()
    model.config.use_cache = False

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_parameters)
    print("Trainable parameters:", trainable_parameters)

    # --------------------------------------------------------
    # 4.3 Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        foreach=False
    )

    optimizer.zero_grad(set_to_none=True)

    print("\n[3] Training Configuration")
    print("Micro batch:", MICRO_BATCH_SIZE)
    print("Accumulation:", GRADIENT_ACCUMULATION_STEPS)
    print("Effective batch:", (
        MICRO_BATCH_SIZE
        * GRADIENT_ACCUMULATION_STEPS
    ))
    print("Maximum optimizer steps:", MAX_OPTIMIZER_STEPS)

    # --------------------------------------------------------
    # 4.4 Monitoring
    # --------------------------------------------------------

    loss_history = []
    moving_window = deque(
        maxlen=MOVING_AVERAGE_WINDOW
    )

    records = []

    total_samples = 0
    total_supervised_tokens = 0
    total_input_tokens = 0

    # Verify parameters changed.
    first_parameter = next(
        p for p in model.parameters()
        if p.requires_grad
    )

    initial_parameter_sample = (
        first_parameter.detach().flatten()[:64].clone()
    )

    torch.cuda.reset_peak_memory_stats(device)

    training_start = time.perf_counter()

    print("\n[4] Training Starts")

    # --------------------------------------------------------
    # 4.5 Training Loop
    # --------------------------------------------------------

    for step, group in enumerate(loader, start=1):

        if step > MAX_OPTIMIZER_STEPS:
            break

        group_tokens = sum(
            item["supervised_tokens"]
            for item in group
        )

        if group_tokens <= 0:
            raise RuntimeError("Invalid supervision group.")

        step_loss = 0.0

        step_input_tokens = 0

        step_lengths = []

        # CUDA timing and peak memory.
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        step_start = time.perf_counter()

        # ----------------------------------------
        # Micro Batch Forward / Backward
        # ----------------------------------------

        for sample in group:

            batch = to_device(sample, device)

            sequence_length = len(
                sample["input_ids"]
            )

            step_lengths.append(sequence_length)
            step_input_tokens += sequence_length

            output = model(
                **batch,
                use_cache=False
            )

            micro_loss = output.loss

            if not torch.isfinite(micro_loss).item():
                raise RuntimeError(
                    f"Non-finite loss at step {step}"
                )

            weight = (
                sample["supervised_tokens"]
                / group_tokens
            )

            weighted_loss = micro_loss * weight

            weighted_loss.backward()

            step_loss += (
                micro_loss.detach().item() * weight
            )

            del output
            del micro_loss
            del weighted_loss
            del batch

        # ----------------------------------------
        # Gradient Clipping
        # ----------------------------------------

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=MAX_GRAD_NORM,
            error_if_nonfinite=True
        )

        # ----------------------------------------
        # Optimizer Update
        # ----------------------------------------

        optimizer.step()

        optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize(device)

        step_time = (
            time.perf_counter() - step_start
        )

        # ----------------------------------------
        # Metrics
        # ----------------------------------------

        moving_window.append(step_loss)
        loss_history.append(step_loss)

        moving_average = (
            sum(moving_window)
            / len(moving_window)
        )

        total_samples += len(group)

        total_supervised_tokens += group_tokens

        total_input_tokens += step_input_tokens

        supervised_tokens_per_second = (
            group_tokens / step_time
        )

        input_tokens_per_second = (
            step_input_tokens / step_time
        )

        peak_memory = (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        )

        record = {
            "optimizer_step": step,
            "samples": len(group),
            "sequence_lengths": step_lengths,
            "supervised_tokens": group_tokens,
            "input_tokens": step_input_tokens,
            "loss": step_loss,
            "moving_average_loss": moving_average,
            "grad_norm_before_clipping": grad_norm.item(),
            "step_seconds": step_time,
            "supervised_tokens_per_second": (
                supervised_tokens_per_second
            ),
            "input_tokens_per_second": (
                input_tokens_per_second
            ),
            "peak_allocated_gib": peak_memory
        }

        records.append(record)

        print(
            f"Step {step:3d}/{MAX_OPTIMIZER_STEPS} | "
            f"Loss={step_loss:.4f} | "
            f"MA10={moving_average:.4f} | "
            f"GradNorm={grad_norm.item():.3f} | "
            f"SupTok/s={supervised_tokens_per_second:.1f} | "
            f"Peak={peak_memory:.3f} GiB"
        )

    # --------------------------------------------------------
    # 4.6 Final Summary
    # --------------------------------------------------------

    torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - training_start

    final_parameter_sample = (
        first_parameter.detach().flatten()[:64]
    )

    parameter_changed = bool(
        torch.any(
            final_parameter_sample != initial_parameter_sample
        ).item()
    )

    print("\n[5] Final Summary")

    print("Optimizer steps:", len(records))
    print("Total samples:", total_samples)

    print(
        "Total supervised tokens:",
        total_supervised_tokens
    )

    print(
        "Total input tokens:",
        total_input_tokens
    )

    print("First loss:", loss_history[0])
    print("Last loss:", loss_history[-1])

    print(
        "Average step loss:",
        sum(loss_history) / len(loss_history)
    )

    print(
        "Global token-weighted loss:",
        sum(
            r["loss"] * r["supervised_tokens"]
            for r in records
        ) / total_supervised_tokens
    )

    print(
        "Overall supervised tokens/s:",
        total_supervised_tokens / elapsed
    )

    print(
        "Overall input tokens/s:",
        total_input_tokens / elapsed
    )

    print(
        "Peak GPU memory:",
        round(
            torch.cuda.max_memory_allocated(device) / 1024**3,
            3
        ),
        "GiB"
    )

    print(
        "Parameter update:",
        "SUCCESS" if parameter_changed else "FAILED"
    )

    if len(records) != MAX_OPTIMIZER_STEPS:
        raise RuntimeError("Optimizer step count mismatch.")

    if not parameter_changed:
        raise RuntimeError("Model parameters did not update.")

    # --------------------------------------------------------
    # 4.7 Save Report
    # --------------------------------------------------------

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "stage": "11.3",
        "model": str(MODEL_PATH),
        "dataset": str(TRAIN_PATH),
        "gpu": torch.cuda.get_device_name(0),
        "dtype": "float32",
        "micro_batch_size": MICRO_BATCH_SIZE,
        "gradient_accumulation_steps": (
            GRADIENT_ACCUMULATION_STEPS
        ),
        "optimizer_steps": len(records),
        "samples_processed": total_samples,
        "total_supervised_tokens": (
            total_supervised_tokens
        ),
        "total_input_tokens": total_input_tokens,
        "elapsed_seconds": elapsed,
        "parameter_updated": parameter_changed,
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
            ensure_ascii=False,
            indent=2
        )

    print("Report saved:", REPORT_PATH)

    print("\n11.3 Stability Test Completed!")

    del optimizer
    del model

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
