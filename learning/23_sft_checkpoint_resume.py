"""
11.5 - Full-parameter SFT Checkpoint / Resume

Phase 1:
    python learning/23_sft_checkpoint_resume.py --phase save

Phase 2:
    python learning/23_sft_checkpoint_resume.py --phase resume

Purpose:
    Verify model, optimizer, RNG and sample-order restoration.

Checkpoint directory:
    ~/Levi/checkpoints/sft/

Learning rate:
    5e-6 (conservative experimental configuration)
"""

import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path("~/Levi").expanduser()

MODEL_PATH = (
    ROOT / "models/Qwen2.5-0.5B-Instruct"
)

TRAIN_PATH = (
    ROOT
    / "datasets/align_anything_zh"
    / "processed/filtered/train_filtered.jsonl"
)

# Model weights / optimizer states belong outside trl.
CHECKPOINT_DIR = ROOT / "checkpoints/sft"

CHECKPOINT_PATH = (
    CHECKPOINT_DIR
    / "day8_step5_full_checkpoint.pt"
)

# Experiment reports remain inside trl/runs.
REPORT_DIR = ROOT / "trl/runs"

SEED = 42
MAX_LENGTH = 1024

MICRO_BATCH_SIZE = 1
ACCUMULATION_STEPS = 8

SAVE_STEP = 5
TOTAL_STEPS = 10

# Reduced from 2e-5.
# This is a candidate value, not a validated optimum.
LEARNING_RATE = 5e-6

WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0


# ============================================================
# 2. Dataset
# ============================================================

class IndexedJSONL:

    def __init__(self, path):

        self.path = path
        self.offsets = []

        with open(path, "rb") as f:

            while True:

                offset = f.tell()
                line = f.readline()

                if not line:
                    break

                if line.strip():
                    self.offsets.append(offset)

    def __len__(self):

        return len(self.offsets)

    def get(self, index):

        with open(self.path, "rb") as f:

            f.seek(self.offsets[index])
            item = json.loads(f.readline())

        ids = item["input_ids"]
        labels = item["labels"]
        mask = item["attention_mask"]

        if not (
            2 <= len(ids) <= MAX_LENGTH
            and len(ids) == len(labels) == len(mask)
        ):
            raise ValueError(
                f"Invalid sample shape: index={index}"
            )

        valid_tokens = sum(
            x != -100 for x in labels[1:]
        )

        if valid_tokens <= 0:
            raise ValueError(
                f"No supervised tokens: index={index}"
            )

        return {
            "input_ids": ids,
            "attention_mask": mask,
            "labels": labels,
            "tokens": valid_tokens,
            "index": index,
        }


def to_gpu(sample, device):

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
# 3. Reproducibility
# ============================================================

def set_seed(seed):

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_sample_order(dataset_size):

    # Independent RNG for deterministic sample order.
    rng = random.Random(SEED)

    return rng.sample(
        range(dataset_size),
        TOTAL_STEPS * ACCUMULATION_STEPS
    )


def collect_rng_state():

    return {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng_state(state):

    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


# ============================================================
# 4. Model + AdamW
# ============================================================

def build_model_optimizer(device):

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.float32,
        low_cpu_mem_usage=True
    ).to(device)

    model.config.use_cache = False
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        foreach=False
    )

    return model, optimizer


# ============================================================
# 5. Checkpoint configuration
# ============================================================

def experiment_config():

    return {
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "micro_batch_size": MICRO_BATCH_SIZE,
        "accumulation_steps": ACCUMULATION_STEPS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "max_grad_norm": MAX_GRAD_NORM,
        "model_path": str(MODEL_PATH),
        "dataset_path": str(TRAIN_PATH),
    }


# ============================================================
# 6. Save checkpoint
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    step,
    sample_order,
    records
):

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if CHECKPOINT_PATH.exists():
        raise FileExistsError(
            "Checkpoint already exists; refusing overwrite: "
            + str(CHECKPOINT_PATH)
        )

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "completed_step": step,
        "sample_order": sample_order,
        "records": records,
        "rng": collect_rng_state(),
        "config": experiment_config(),
    }

    # Save to a temporary file first.
    # Rename only after successful serialization.
    temporary_path = CHECKPOINT_PATH.with_suffix(
        ".pt.tmp"
    )

    if temporary_path.exists():
        raise FileExistsError(
            "Temporary checkpoint already exists: "
            + str(temporary_path)
        )

    print("\n[Checkpoint] Saving...")

    try:

        torch.save(
            checkpoint,
            temporary_path
        )

        temporary_path.rename(CHECKPOINT_PATH)

    except Exception:

        if temporary_path.exists():
            temporary_path.unlink()

        raise

    size_gib = (
        CHECKPOINT_PATH.stat().st_size / 1024**3
    )

    print("Checkpoint saved:", CHECKPOINT_PATH)
    print(f"Checkpoint size: {size_gib:.3f} GiB")
    print("Completed step:", step)
    print("Learning rate:", LEARNING_RATE)


# ============================================================
# 7. Load checkpoint
# ============================================================

def load_checkpoint(model, optimizer):

    print("\n[Checkpoint] Loading...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    saved_config = checkpoint["config"]
    current_config = experiment_config()

    if saved_config != current_config:
        raise RuntimeError(
            "Checkpoint configuration mismatch.\n"
            f"Saved: {saved_config}\n"
            f"Current: {current_config}"
        )

    model.load_state_dict(
        checkpoint["model"],
        strict=True
    )

    optimizer.load_state_dict(
        checkpoint["optimizer"]
    )

    # Ensure the restored optimizer LR is correct.
    for group in optimizer.param_groups:

        if group["lr"] != LEARNING_RATE:
            raise RuntimeError(
                "Restored optimizer learning rate mismatch"
            )

    start_step = checkpoint["completed_step"]
    sample_order = checkpoint["sample_order"]
    records = checkpoint["records"]

    # Restore RNG after model / optimizer loading.
    restore_rng_state(checkpoint["rng"])

    del checkpoint
    gc.collect()

    model.train()

    print("Restored completed step:", start_step)
    print("Restored learning rate:", LEARNING_RATE)
    print("Optimizer state restored: YES")
    print("Sample order restored: YES")
    print("RNG states restored: YES")

    return start_step, sample_order, records


# ============================================================
# 8. One optimizer step
# ============================================================

def train_one_step(
    model,
    optimizer,
    dataset,
    indices,
    device,
    step
):

    samples = [
        dataset.get(index)
        for index in indices
    ]

    group_tokens = sum(
        sample["tokens"]
        for sample in samples
    )

    if group_tokens <= 0:
        raise RuntimeError("No supervised tokens")

    optimizer.zero_grad(set_to_none=True)

    step_loss = 0.0

    torch.cuda.synchronize(device)
    start = time.perf_counter()

    # Gradient accumulation.
    for sample in samples:

        batch = to_gpu(sample, device)

        output = model(
            **batch,
            use_cache=False
        )

        loss = output.loss

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Non-finite loss at step {step}"
            )

        weight = sample["tokens"] / group_tokens

        (loss * weight).backward()

        step_loss += (
            loss.detach().item() * weight
        )

        del batch, output, loss

    # Clip after all micro batches.
    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=MAX_GRAD_NORM,
        error_if_nonfinite=True
    )

    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    torch.cuda.synchronize(device)

    elapsed = time.perf_counter() - start

    result = {
        "step": step,
        "sample_indices": indices,
        "supervised_tokens": group_tokens,
        "loss": step_loss,
        "grad_norm_before_clipping": grad_norm.item(),
        "learning_rate": optimizer.param_groups[0]["lr"],
        "seconds": elapsed,
    }

    print(
        f"Step {step:2d}/{TOTAL_STEPS} | "
        f"Loss={step_loss:.6f} | "
        f"GradNorm={grad_norm.item():.4f} | "
        f"LR={LEARNING_RATE:.1e} | "
        f"Tokens={group_tokens} | "
        f"Time={elapsed:.2f}s"
    )

    return result


# ============================================================
# 9. Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--phase",
        required=True,
        choices=["save", "resume"]
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    set_seed(SEED)

    device = torch.device("cuda:0")

    print("=" * 70)
    print("11.5 - SFT Checkpoint / Resume")
    print("=" * 70)

    print("Phase:", args.phase)
    print("GPU:", torch.cuda.get_device_name(0))
    print("Learning rate:", LEARNING_RATE)
    print("Checkpoint directory:", CHECKPOINT_DIR)
    print("Report directory:", REPORT_DIR)

    dataset = IndexedJSONL(TRAIN_PATH)

    print("Dataset size:", len(dataset))

    sample_order = make_sample_order(len(dataset))

    model, optimizer = build_model_optimizer(device)

    print(
        "Model parameters:",
        sum(p.numel() for p in model.parameters())
    )

    records = []

    if args.phase == "save":

        if CHECKPOINT_PATH.exists():
            raise FileExistsError(
                "Checkpoint exists. Not overwriting."
            )

        start_step = 0
        end_step = SAVE_STEP

    else:

        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                CHECKPOINT_PATH
            )

        (
            start_step,
            loaded_order,
            records
        ) = load_checkpoint(model, optimizer)

        if start_step != SAVE_STEP:
            raise RuntimeError(
                f"Expected step {SAVE_STEP}, got {start_step}"
            )

        if loaded_order != sample_order:
            raise RuntimeError(
                "Dataset sample order mismatch"
            )

        end_step = TOTAL_STEPS

    print(
        f"\nTraining from step "
        f"{start_step + 1} to {end_step}"
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    for step in range(
        start_step + 1,
        end_step + 1
    ):

        begin = (
            (step - 1) * ACCUMULATION_STEPS
        )

        end = begin + ACCUMULATION_STEPS

        indices = sample_order[begin:end]

        record = train_one_step(
            model,
            optimizer,
            dataset,
            indices,
            device,
            step
        )

        records.append(record)

    # --------------------------------------------------------
    # Save after first five steps
    # --------------------------------------------------------

    if args.phase == "save":

        save_checkpoint(
            model=model,
            optimizer=optimizer,
            step=SAVE_STEP,
            sample_order=sample_order,
            records=records
        )

        report_name = (
            "day8_checkpoint_phase1.json"
        )

    else:

        report_name = (
            "day8_checkpoint_phase2.json"
        )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = REPORT_DIR / report_name

    report = {
        "stage": "11.5",
        "phase": args.phase,
        "completed_steps": end_step,
        "learning_rate": LEARNING_RATE,
        "checkpoint": str(CHECKPOINT_PATH),
        "config": experiment_config(),
        "records": records,
    }

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n[Verification]")
    print("Completed steps:", end_step)
    print("Recorded steps:", len(records))
    print("Learning rate:", LEARNING_RATE)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Report:", report_path)

    if len(records) != end_step:
        raise RuntimeError(
            "Record count mismatch"
        )

    if args.phase == "resume":
        print("Resume verification: SUCCESS")

    print("\n11.5 Experiment Completed!")

    del optimizer, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
