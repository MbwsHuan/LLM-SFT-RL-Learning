import os
import gc
import json
import time
import torch

from transformers import AutoModelForCausalLM

MODEL_PATH = os.path.expanduser(
    "~/Levi/models/Qwen2.5-0.5B-Instruct"
)

SAMPLE_PATH = os.path.expanduser(
    "~/Levi/trl/runs/real_batch_selected_samples.jsonl"
)

OUTPUT_PATH = os.path.expanduser(
    "~/Levi/trl/runs/final_real_batch_benchmark.json"
)

DEVICE = "cuda:0"
LR = 2e-5
DTYPE = torch.float32

# Explicitly assign sample IDs to each experiment.
CONFIGS = [
    {"name": "A", "batch": 1, "length": 512, "ids": [132]},
    {"name": "B", "batch": 1, "length": 1024, "ids": [9311]},
    {"name": "C", "batch": 2, "length": 512, "ids": [132, 411]},
    {"name": "D", "batch": 2, "length": 1024, "ids": [9311, 121]},
]


def load_samples():

    result = {}

    with open(SAMPLE_PATH, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            result[item["sample_id"]] = item

    return result


def build_batch(sample_dict, config):

    rows = []
    max_length = config["length"]

    for sample_id in config["ids"]:

        item = sample_dict[sample_id]

        ids = item["input_ids"]
        labels = item["labels"]

        assert len(ids) == len(labels)
        assert len(ids) <= max_length
        assert any(x != -100 for x in labels)

        padding = max_length - len(ids)

        rows.append({
            "input_ids": ids + [151643] * padding,
            "attention_mask": [1] * len(ids) + [0] * padding,
            "labels": labels + [-100] * padding,
            "real_length": len(ids),
            "answer_tokens": sum(x != -100 for x in labels),
        })

    batch = {
        "input_ids": torch.tensor(
            [x["input_ids"] for x in rows],
            dtype=torch.long,
            device=DEVICE
        ),
        "attention_mask": torch.tensor(
            [x["attention_mask"] for x in rows],
            dtype=torch.long,
            device=DEVICE
        ),
        "labels": torch.tensor(
            [x["labels"] for x in rows],
            dtype=torch.long,
            device=DEVICE
        )
    }

    return batch, rows


def run_one(model, initial_state, sample_dict, config):

    print("\n" + "=" * 65)
    print(
        f"Experiment {config['name']}: "
        f"Batch={config['batch']}, "
        f"Length={config['length']}, "
        f"IDs={config['ids']}"
    )

    batch = None
    outputs = None
    loss = None
    optimizer = None

    try:

        # Restore identical initial weights.
        model.load_state_dict(initial_state)
        model.zero_grad(set_to_none=True)

        batch, rows = build_batch(sample_dict, config)

        print("\n[1] Sample Information")

        for sample_id, row in zip(config["ids"], rows):

            print(
                f"ID={sample_id} | "
                f"Real={row['real_length']} | "
                f"Padding={config['length']-row['real_length']} | "
                f"Answer={row['answer_tokens']}"
            )

        valid_tokens = (
            batch["labels"] != -100
        ).sum().item()

        print("Input shape:", tuple(batch["input_ids"].shape))
        print("Effective supervised tokens:", valid_tokens)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR
        )

        parameter = next(model.parameters())
        before = parameter.detach()[:8].clone()

        optimizer.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        # Forward
        start = time.perf_counter()

        outputs = model(
            **batch,
            use_cache=False
        )

        loss = outputs.loss

        torch.cuda.synchronize()
        forward_time = time.perf_counter() - start

        if not torch.isfinite(loss).item():
            raise RuntimeError("Loss is NaN or Inf")

        print("\n[2] Forward")
        print("Loss:", loss.item())
        print("Forward time:", round(forward_time, 4), "s")

        # Backward
        start = time.perf_counter()

        loss.backward()

        torch.cuda.synchronize()
        backward_time = time.perf_counter() - start

        gradients = [
            p.grad for p in model.parameters()
            if p.grad is not None
        ]

        if not gradients:
            raise RuntimeError("No gradients found")

        if not all(
            torch.isfinite(g).all().item()
            for g in gradients
        ):
            raise RuntimeError("Invalid gradients")

        print("\n[3] Backward")
        print("Backward time:", round(backward_time, 4), "s")
        print("Gradient validation: SUCCESS")

        # Optimizer
        start = time.perf_counter()

        optimizer.step()

        torch.cuda.synchronize()
        optimizer_time = time.perf_counter() - start

        after = parameter.detach()[:8]

        difference = (after - before).abs().max().item()

        if difference == 0:
            raise RuntimeError("Parameters did not update")

        print("\n[4] Optimizer")
        print("Optimizer time:", round(optimizer_time, 4), "s")
        print("Parameter difference:", difference)

        # Memory
        peak_allocated = torch.cuda.max_memory_allocated() / 1024**3
        peak_reserved = torch.cuda.max_memory_reserved() / 1024**3

        total_time = (
            forward_time + backward_time + optimizer_time
        )

        print("\n[5] Memory")
        print("Peak Allocated:", round(peak_allocated, 3), "GiB")
        print("Peak Reserved:", round(peak_reserved, 3), "GiB")
        print("Total time:", round(total_time, 4), "s")
        print("Status: SUCCESS")

        return {
            "experiment": config["name"],
            "batch_size": config["batch"],
            "sequence_length": config["length"],
            "sample_ids": config["ids"],
            "real_lengths": [x["real_length"] for x in rows],
            "answer_tokens": [x["answer_tokens"] for x in rows],
            "supervised_tokens": valid_tokens,
            "loss": loss.item(),
            "forward_time": forward_time,
            "backward_time": backward_time,
            "optimizer_time": optimizer_time,
            "total_time": total_time,
            "peak_allocated_gib": peak_allocated,
            "peak_reserved_gib": peak_reserved,
            "parameter_difference": difference,
            "status": "SUCCESS"
        }

    except torch.cuda.OutOfMemoryError:

        print("Status: OOM")

        return {
            "experiment": config["name"],
            "batch_size": config["batch"],
            "sequence_length": config["length"],
            "status": "OOM"
        }

    except Exception as e:

        print("Status: FAILED")
        print("Reason:", repr(e))

        return {
            "experiment": config["name"],
            "batch_size": config["batch"],
            "sequence_length": config["length"],
            "status": "FAILED",
            "error": str(e)
        }

    finally:

        model.zero_grad(set_to_none=True)

        del optimizer
        del batch
        del outputs
        del loss

        gc.collect()
        torch.cuda.empty_cache()


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    print("=" * 65)
    print("Final Real Batch Stress Test")
    print("=" * 65)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    sample_dict = load_samples()

    required_ids = {132, 411, 9311, 121}

    if not required_ids.issubset(sample_dict):
        raise RuntimeError("Selected sample IDs are missing")

    print("\n[1] Selected samples verified")

    for sample_id in sorted(required_ids):

        x = sample_dict[sample_id]

        print(
            f"ID={sample_id} | "
            f"Total={x['total_length']} | "
            f"Answer={x['answer_length']}"
        )

    print("\n[2] Loading Model")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=DTYPE,
        low_cpu_mem_usage=True
    )

    model.to(DEVICE)
    model.train()
    model.config.use_cache = False

    print("Model loaded.")

    print("\n[3] Saving Initial Weights")

    initial_state = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }

    results = []

    print("\n[4] Running Final Experiments")

    for config in CONFIGS:

        result = run_one(
            model,
            initial_state,
            sample_dict,
            config
        )

        results.append(result)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 85)
    print("FINAL SUMMARY")
    print("=" * 85)

    for r in results:

        print(
            f"{r['experiment']} | "
            f"Batch={r['batch_size']} | "
            f"Length={r['sequence_length']} | "
            f"Peak={r.get('peak_allocated_gib', 'N/A')} | "
            f"Status={r['status']}"
        )

    print("\nSaved:", OUTPUT_PATH)

    del initial_state
    del model

    gc.collect()
    torch.cuda.empty_cache()

    print("Final benchmark completed.")


if __name__ == "__main__":
    main()
