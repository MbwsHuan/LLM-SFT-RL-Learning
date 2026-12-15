import os
import json
import mmap

import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================
# Day 7: Large-scale SFT Dataset and DataLoader
# ============================================================

DATA_DIR = os.path.expanduser(
    "~/Levi/datasets/align_anything_zh/processed/filtered"
)

TRAIN_PATH = os.path.join(
    DATA_DIR, "train_filtered.jsonl"
)

VAL_PATH = os.path.join(
    DATA_DIR, "validation_filtered.jsonl"
)

PAD_TOKEN_ID = 151643

BATCH_SIZE = 2
NUM_WORKERS = 0


# ============================================================
# 1. Dataset
# ============================================================

class SFTDataset(Dataset):

    def __init__(self, file_path):

        self.file_path = file_path
        self.offsets = []

        # Build byte offsets without loading all samples.
        with open(file_path, "rb") as f:

            while True:

                offset = f.tell()
                line = f.readline()

                if not line:
                    break

                self.offsets.append(offset)

        # Memory-map the JSONL file.
        self.file = open(file_path, "rb")
        self.mm = mmap.mmap(
            self.file.fileno(),
            length=0,
            access=mmap.ACCESS_READ
        )

        print(f"Indexed samples: {len(self.offsets)}")

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):

        self.mm.seek(self.offsets[index])

        line = self.mm.readline()

        item = json.loads(line)

        return {
            "input_ids": item["input_ids"],
            "attention_mask": item["attention_mask"],
            "labels": item["labels"]
        }


# ============================================================
# 2. Data Collator
# ============================================================

class SFTDataCollator:

    def __call__(self, features):

        max_length = max(
            len(x["input_ids"]) for x in features
        )

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for item in features:

            input_ids = item["input_ids"]
            attention_mask = item["attention_mask"]
            labels = item["labels"]

            padding_length = (
                max_length - len(input_ids)
            )

            # Input IDs: pad with PAD_TOKEN_ID.
            input_ids = (
                input_ids
                + [PAD_TOKEN_ID] * padding_length
            )

            # Attention Mask: pad with 0.
            attention_mask = (
                attention_mask
                + [0] * padding_length
            )

            # Labels: pad with -100.
            labels = (
                labels
                + [-100] * padding_length
            )

            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_labels.append(labels)

        return {
            "input_ids": torch.tensor(
                batch_input_ids,
                dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                batch_attention_mask,
                dtype=torch.long
            ),
            "labels": torch.tensor(
                batch_labels,
                dtype=torch.long
            )
        }


# ============================================================
# 3. Main Experiment
# ============================================================

def main():

    print("=" * 65)
    print("Day 7: SFT Dataset and DataLoader")
    print("=" * 65)

    # --------------------------------------------------------
    # 3.1 Load Dataset
    # --------------------------------------------------------

    print("\n[1] Loading Dataset")

    train_dataset = SFTDataset(TRAIN_PATH)
    val_dataset = SFTDataset(VAL_PATH)

    print("Train samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    # --------------------------------------------------------
    # 3.2 Read One Sample
    # --------------------------------------------------------

    print("\n[2] Inspecting One Sample")

    sample = train_dataset[0]

    print("Input IDs length:", len(sample["input_ids"]))
    print("Attention Mask length:",
          len(sample["attention_mask"]))
    print("Labels length:", len(sample["labels"]))

    print(
        "Supervised tokens:",
        sum(x != -100 for x in sample["labels"])
    )

    # --------------------------------------------------------
    # 3.3 Build DataLoader
    # --------------------------------------------------------

    print("\n[3] Building DataLoader")

    collator = SFTDataCollator()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        collate_fn=collator,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=collator,
        drop_last=False
    )

    print("Batch size:", BATCH_SIZE)
    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # --------------------------------------------------------
    # 3.4 Inspect Training Batches
    # --------------------------------------------------------

    print("\n[4] Inspecting Training Batches")

    for batch_index, batch in enumerate(train_loader):

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]

        print(f"\nBatch {batch_index + 1}")

        print("Input IDs shape:", tuple(input_ids.shape))
        print("Attention Mask shape:",
              tuple(attention_mask.shape))
        print("Labels shape:", tuple(labels.shape))

        real_tokens = attention_mask.sum().item()

        padding_tokens = (
            attention_mask == 0
        ).sum().item()

        effective_tokens = (
            labels != -100
        ).sum().item()

        print("Real tokens:", real_tokens)
        print("Padding tokens:", padding_tokens)
        print("Effective loss tokens:", effective_tokens)

        # Verify dimensions.
        assert input_ids.shape == attention_mask.shape
        assert input_ids.shape == labels.shape

        # Verify Padding.
        assert torch.all(
            input_ids[attention_mask == 0] == PAD_TOKEN_ID
        )

        assert torch.all(
            labels[attention_mask == 0] == -100
        )

        # Verify that Padding is excluded from loss.
        assert torch.all(
            labels[attention_mask == 0] == -100
        )

        print("Batch validation: SUCCESS")

        if batch_index == 2:
            break

    # --------------------------------------------------------
    # 3.5 Inspect Validation Batch
    # --------------------------------------------------------

    print("\n[5] Validation Batch")

    val_batch = next(iter(val_loader))

    print(
        "Validation Input IDs:",
        tuple(val_batch["input_ids"].shape)
    )

    print(
        "Validation Labels:",
        tuple(val_batch["labels"].shape)
    )

    print("\nDay 7 Dataset and DataLoader completed!")


if __name__ == "__main__":
    main()
