import os
import json

DATA_PATH = os.path.expanduser(
    "~/Levi/datasets/align_anything_zh/"
    "processed/filtered/train_filtered.jsonl"
)

OUTPUT_PATH = os.path.expanduser(
    "~/Levi/trl/runs/real_batch_selected_samples.jsonl"
)

samples = []

print("Loading training dataset...")

with open(DATA_PATH, encoding="utf-8") as f:
    for idx, line in enumerate(f):
        item = json.loads(line)

        total = len(item["input_ids"])
        answer = sum(
            x != -100 for x in item["labels"]
        )
        prompt = total - answer

        if answer > 0 and total <= 1024:
            samples.append({
                "sample_id": idx,
                "total_length": total,
                "prompt_length": prompt,
                "answer_length": answer,
                "item": item
            })

print("Available samples:", len(samples))


# Select samples nearest to target Answer lengths.
# Each selected sample must fit its corresponding
# maximum sequence length without truncation.

selected = []

def choose(target, max_length):

    candidates = [
        x for x in samples
        if x["total_length"] <= max_length
        and x["sample_id"] not in [
            y["sample_id"] for y in selected
        ]
    ]

    if not candidates:
        raise RuntimeError(
            f"No candidate for target={target}, "
            f"max_length={max_length}"
        )

    best = min(
        candidates,
        key=lambda x: abs(
            x["answer_length"] - target
        )
    )

    selected.append(best)

    return best


# 512-token group
s512_long = choose(350, 512)
s512_short = choose(200, 512)

# 1024-token group
s1024_long = choose(550, 1024)
s1024_medium = choose(400, 1024)


groups = {
    "B1_L512": [s512_long],
    "B2_L512": [s512_long, s512_short],
    "B1_L1024": [s1024_long],
    "B2_L1024": [s1024_long, s1024_medium]
}

print("\nSelected Samples")
print("=" * 75)

for group_name, group in groups.items():

    print(f"\n{group_name}")

    for x in group:

        print(
            f"ID={x['sample_id']} | "
            f"Total={x['total_length']} | "
            f"Prompt={x['prompt_length']} | "
            f"Answer={x['answer_length']}"
        )


os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:

    for x in selected:

        record = {
            "sample_id": x["sample_id"],
            "total_length": x["total_length"],
            "prompt_length": x["prompt_length"],
            "answer_length": x["answer_length"],
            **x["item"]
        }

        f.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )

print("\nSelected sample file saved:")
print(OUTPUT_PATH)

print("\nSample selection completed.")
