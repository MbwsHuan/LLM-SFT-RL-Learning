"""
Day 8 - Section 11.4
SFT training with validation before and after 50 optimizer steps.

This script does not overwrite previous experiments.
"""

import json
import math
import mmap
import random
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import AutoModelForCausalLM


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path("~/Levi").expanduser()

MODEL_PATH = ROOT / "models/Qwen2.5-0.5B-Instruct"

DATA_DIR = ROOT / "datasets/align_anything_zh/processed/filtered"

TRAIN_PATH = DATA_DIR / "train_filtered.jsonl"
VAL_PATH = DATA_DIR / "validation_filtered.jsonl"

REPORT_PATH = ROOT / "trl/runs/day8_sft_validation.json"

SEED = 42

MAX_LENGTH = 1024
TRAIN_STEPS = 50
ACCUMULATION_STEPS = 8
MICRO_BATCH_SIZE = 1

VAL_SAMPLES = 100

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0


# ============================================================
# 2. Dataset
# ============================================================

class JSONLDataset(Dataset):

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
        self.mapping = None

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):

        if self.mapping is None:

            self.file = open(self.path, "rb")

            self.mapping = mmap.mmap(
                self.file.fileno(),
                0,
                access=mmap.ACCESS_READ
            )

        self.mapping.seek(self.offsets[index])

        item = json.loads(self.mapping.readline())

        ids = item["input_ids"]
        labels = item["labels"]
        mask = item["attention_mask"]

        if not (
            len(ids) == len(labels) == len(mask)
        ):
            raise ValueError("Invalid sample dimensions")

        if not 2 <= len(ids) <= MAX_LENGTH:
            raise ValueError("Invalid sequence length")

        valid_tokens = sum(
            x != -100 for x in labels[1:]
        )

        if valid_tokens == 0:
            raise ValueError("No supervised tokens")

        return {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": labels,
            "valid_tokens": valid_tokens,
            "index": index,
        }

    def close(self):

        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None

        if self.file is not None:
            self.file.close()
            self.file = None


# ============================================================
# 3. Tensor conversion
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
# 4. Validation
# ============================================================

@torch.no_grad()
def evaluate(model, val_loader, device, stage):

    print(f"\n[{stage}] Validation")

    model.eval()

    total_loss_sum = 0.0
    total_tokens = 0
    total_samples = 0

    start = time.perf_counter()

    for sample_list in val_loader:

        sample = sample_list[0]

        batch = make_batch(sample, device)

        outputs = model(
            **batch,
            use_cache=False
        )

        loss = outputs.loss

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite validation loss"
            )

        count = sample["valid_tokens"]

        total_loss_sum += loss.item() * count
        total_tokens += count
        total_samples += 1

        del batch, outputs

    torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - start

    validation_loss = (
        total_loss_sum / total_tokens
    )

    perplexity = math.exp(validation_loss)

    result = {
        "samples": total_samples,
        "supervised_tokens": total_tokens,
        "loss": validation_loss,
        "perplexity": perplexity,
        "elapsed_seconds": elapsed
    }

    print("Samples:", total_samples)
    print("Supervised tokens:", total_tokens)
    print("Validation Loss:", validation_loss)
    print("Perplexity:", perplexity)
    print("Elapsed:", round(elapsed, 2), "s")

    return result


# ============================================================
# 5. Training
# ============================================================

def train(model, train_loader, device):

    print("\n[Training] Starting 50 optimizer updates")

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        foreach=False
    )

    optimizer.zero_grad(set_to_none=True)

    records = []
    global_peak_memory = 0.0

    for step, group in enumerate(train_loader, 1):

        if step > TRAIN_STEPS:
            break

        group_tokens = sum(
            x["valid_tokens"] for x in group
        )

        if group_tokens <= 0:
            raise RuntimeError("Empty accumulation group")

        step_loss = 0.0

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()

        for sample in group:

            batch = make_batch(sample, device)

            outputs = model(
                **batch,
                use_cache=False
            )

            micro_loss = outputs.loss

            if not torch.isfinite(micro_loss).item():
                raise RuntimeError(
                    f"Invalid train loss at step {step}"
                )

            weight = (
                sample["valid_tokens"]
                / group_tokens
            )

            (micro_loss * weight).backward()

            step_loss += micro_loss.item() * weight

            del batch, outputs, micro_loss

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=MAX_GRAD_NORM,
            error_if_nonfinite=True
        )

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize(device)

        elapsed = time.perf_counter() - start

        peak = (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        )

        global_peak_memory = max(
            global_peak_memory,
            peak
        )

        records.append({
            "step": step,
            "loss": step_loss,
            "supervised_tokens": group_tokens,
            "gradient_norm": grad_norm.item(),
            "step_seconds": elapsed,
            "peak_allocated_gib": peak
        })

        if step == 1 or step % 5 == 0:

            print(
                f"Step {step:3d}/{TRAIN_STEPS} | "
                f"Loss={step_loss:.4f} | "
                f"GradNorm={grad_norm.item():.3f} | "
                f"Peak={peak:.3f} GiB"
            )

    if len(records) != TRAIN_STEPS:
        raise RuntimeError(
            "Optimizer step count mismatch"
        )

    print("Training completed.")
    print("Global peak memory:", global_peak_memory, "GiB")

    del optimizer

    return {
        "optimizer_steps": len(records),
        "global_peak_allocated_gib": global_peak_memory,
        "steps": records
    }


# ============================================================
# 6. Main
# ============================================================

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda:0")

    print("=" * 70)
    print("Day 8 / 11.4 - SFT Train / Validation Comparison")
    print("=" * 70)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    train_dataset = JSONLDataset(TRAIN_PATH)
    val_dataset = JSONLDataset(VAL_PATH)

    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    # Select a fixed validation subset.
    rng = random.Random(SEED)

    selected_indices = rng.sample(
        range(len(val_dataset)),
        VAL_SAMPLES
    )

    val_subset = Subset(
        val_dataset,
        selected_indices
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda x: x
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=ACCUMULATION_STEPS,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
        collate_fn=lambda x: x
    )

    print("\n[1] Loading Model")

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.float32,
        low_cpu_mem_usage=True
    ).to(device)

    model.config.use_cache = False

    print(
        "Model parameters:",
        sum(p.numel() for p in model.parameters())
    )

    # --------------------------------------------------------
    # A. Before training
    # --------------------------------------------------------

    before = evaluate(
        model,
        val_loader,
        device,
        stage="Before Training"
    )

    # --------------------------------------------------------
    # B. Train
    # --------------------------------------------------------

    training = train(
        model,
        train_loader,
        device
    )

    # --------------------------------------------------------
    # C. After training
    # --------------------------------------------------------

    after = evaluate(
        model,
        val_loader,
        device,
        stage="After Training"
    )

    # --------------------------------------------------------
    # D. Compare
    # --------------------------------------------------------

    loss_change = (
        after["loss"] - before["loss"]
    )

    ppl_change = (
        after["perplexity"]
        - before["perplexity"]
    )

    print("\n" + "=" * 70)
    print("FINAL VALIDATION COMPARISON")
    print("=" * 70)

    print("Before Loss:", before["loss"])
    print("After Loss:", after["loss"])
    print("Loss Change:", loss_change)

    print("Before PPL:", before["perplexity"])
    print("After PPL:", after["perplexity"])
    print("PPL Change:", ppl_change)

    print(
        "Validation improved:",
        after["loss"] < before["loss"]
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "stage": "11.4",
        "model": str(MODEL_PATH),
        "training_steps": TRAIN_STEPS,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "accumulation_steps": ACCUMULATION_STEPS,
        "validation_indices": selected_indices,
        "before_training": before,
        "training": training,
        "after_training": after,
        "loss_change": loss_change,
        "perplexity_change": ppl_change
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

    train_dataset.close()
    val_dataset.close()

    print("\n11.4 Experiment Completed!")


if __name__ == "__main__":
    main()
