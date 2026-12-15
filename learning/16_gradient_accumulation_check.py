import os
import gc
import json
import torch

from transformers import AutoModelForCausalLM

MODEL_PATH = os.path.expanduser(
    "~/Levi/models/Qwen2.5-0.5B-Instruct"
)

DATA_PATH = (
    "runs/real_batch_selected_samples.jsonl"
)

OUTPUT_PATH = (
    "runs/gradient_accumulation_check.json"
)

DEVICE = "cuda:0"
PAD_ID = 151643
MAX_LENGTH = 512
SAMPLE_IDS = [132, 411]

LR = 2e-5
ATOL = 1e-6
RTOL = 1e-4


def load_samples():

    samples = {}

    with open(DATA_PATH, encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            samples[x["sample_id"]] = x

    return [samples[i] for i in SAMPLE_IDS]


def make_batch(samples):

    input_ids = []
    attention_mask = []
    labels = []

    for sample in samples:

        ids = sample["input_ids"]
        target = sample["labels"]

        assert len(ids) == len(target)
        assert len(ids) <= MAX_LENGTH

        padding = MAX_LENGTH - len(ids)

        input_ids.append(
            ids + [PAD_ID] * padding
        )

        attention_mask.append(
            [1] * len(ids) + [0] * padding
        )

        labels.append(
            target + [-100] * padding
        )

    return {
        "input_ids": torch.tensor(
            input_ids, dtype=torch.long, device=DEVICE
        ),
        "attention_mask": torch.tensor(
            attention_mask, dtype=torch.long, device=DEVICE
        ),
        "labels": torch.tensor(
            labels, dtype=torch.long, device=DEVICE
        )
    }


def valid_token_count(labels):

    # Causal LM shifts labels internally.
    return (labels[:, 1:] != -100).sum().item()


def get_gradients(model):

    result = {}

    for name, parameter in model.named_parameters():

        if parameter.grad is not None:
            result[name] = parameter.grad.detach().cpu().clone()

    return result


def gradient_statistics(grads):

    squared_sum = 0.0
    max_abs = 0.0
    count = 0

    for grad in grads.values():

        g = grad.double()

        squared_sum += torch.sum(g * g).item()
        max_abs = max(max_abs, g.abs().max().item())
        count += g.numel()

    return {
        "gradient_tensor_count": len(grads),
        "gradient_parameter_count": count,
        "gradient_l2_norm": squared_sum ** 0.5,
        "gradient_max_abs": max_abs
    }


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    print("=" * 65)
    print("Gradient Accumulation Correctness Verification")
    print("=" * 65)

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    samples = load_samples()

    print("\n[1] Samples")

    for x in samples:

        print(
            f"ID={x['sample_id']} | "
            f"Total={x['total_length']} | "
            f"Answer={x['answer_length']}"
        )

    batch = make_batch(samples)

    total_tokens = valid_token_count(batch["labels"])

    print("\nTotal effective supervised tokens:", total_tokens)

    print("\n[2] Loading Model")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float32,
        low_cpu_mem_usage=True
    ).to(DEVICE)

    # Disable dropout, but keep autograd enabled.
    model.eval()
    model.config.use_cache = False

    print("Model loaded.")
    print("Training mode:", model.training)

    # ------------------------------------------------
    # A. Standard Batch=2
    # ------------------------------------------------

    print("\n" + "=" * 65)
    print("A. Standard Batch=2")
    print("=" * 65)

    model.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()

    output_a = model(
        **batch,
        use_cache=False
    )

    loss_a = output_a.loss
    loss_a_value = loss_a.item()

    print("Loss:", loss_a_value)

    loss_a.backward()
    del loss_a, output_a

    gradients_a = get_gradients(model)

    stats_a = gradient_statistics(gradients_a)

    print("Gradient L2 norm:", stats_a["gradient_l2_norm"])
    print("Gradient max abs:", stats_a["gradient_max_abs"])

    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    # ------------------------------------------------
    # B. Micro Batch=1, Accumulation=2
    # ------------------------------------------------

    print("\n" + "=" * 65)
    print("B. Micro Batch=1, Accumulation=2")
    print("=" * 65)

    model.zero_grad(set_to_none=True)

    losses_b = []
    token_counts = []

    for i, sample in enumerate(samples):

        micro = make_batch([sample])

        count = valid_token_count(micro["labels"])

        output = model(
            **micro,
            use_cache=False
        )

        micro_loss = output.loss

        # Token-weighted gradient accumulation.
        weighted_loss = micro_loss * (count / total_tokens)

        print(
            f"Micro Batch {i+1} | "
            f"Tokens={count} | "
            f"Loss={micro_loss.item():.8f} | "
            f"Weight={count/total_tokens:.6f}"
        )

        weighted_loss.backward()

        losses_b.append(micro_loss.item())
        token_counts.append(count)

        del output, weighted_loss, micro
        torch.cuda.empty_cache()

    gradients_b = get_gradients(model)

    stats_b = gradient_statistics(gradients_b)

    weighted_loss_b = sum(
        l * n / total_tokens
        for l, n in zip(losses_b, token_counts)
    )

    print("\nAccumulated Loss:", weighted_loss_b)
    print("Gradient L2 norm:", stats_b["gradient_l2_norm"])
    print("Gradient max abs:", stats_b["gradient_max_abs"])

    # ------------------------------------------------
    # C. Compare gradients
    # ------------------------------------------------

    print("\n" + "=" * 65)
    print("C. Gradient Comparison")
    print("=" * 65)

    if gradients_a.keys() != gradients_b.keys():
        raise RuntimeError("Gradient parameter sets differ")

    global_max_diff = 0.0
    global_max_relative_diff = 0.0
    global_squared_diff = 0.0
    global_squared_ref = 0.0

    failed = []

    global_max_diff = 0.0
    global_max_relative_diff = 0.0
    global_squared_diff = 0.0
    global_squared_ref = 0.0
    global_dot = 0.0

    for name in gradients_a:

        ga = gradients_a[name].double()
        gb = gradients_b[name].double()

        difference = (ga - gb).abs()

        max_diff = difference.max().item()

        denominator = ga.abs().max().item() + 1e-12
        relative_diff = max_diff / denominator

        global_max_diff = max(
            global_max_diff, max_diff
        )

        global_max_relative_diff = max(
            global_max_relative_diff, relative_diff
        )

        global_squared_diff += (
            difference.square().sum().item()
        )

        global_squared_ref += (
            ga.square().sum().item()
        )

        global_dot += (
            (ga * gb).sum().item()
        )

        if not torch.isfinite(ga).all():
            failed.append(name)

        if not torch.isfinite(gb).all():
            failed.append(name)

    relative_l2_error = (
        global_squared_diff /
        (global_squared_ref + 1e-30)
    ) ** 0.5

    gradient_norm_a = global_squared_ref ** 0.5

    gradient_norm_b = sum(
        g.double().square().sum().item()
        for g in gradients_b.values()
    ) ** 0.5

    cosine_similarity = global_dot / (
        gradient_norm_a * gradient_norm_b + 1e-30
    )

    loss_difference = abs(
        loss_a_value - weighted_loss_b
    )

    loss_relative_error = loss_difference / (
        abs(loss_a_value) + 1e-30
    )

    print("Max absolute difference:", global_max_diff)
    print("Max relative difference:", global_max_relative_diff)
    print("Relative L2 error:", relative_l2_error)
    print("Gradient cosine similarity:", cosine_similarity)
    print("Loss relative error:", loss_relative_error)
    print("Non-finite gradient tensors:", len(failed))

    # Numerical equivalence criteria for this FP32 experiment.
    gradient_match = (
        len(failed) == 0
        and relative_l2_error <= 1e-4
        and cosine_similarity >= 0.999999
    )

    loss_match = loss_relative_error <= 1e-6

    print("Loss equivalence:", loss_match)

    print(
        "Gradient equivalence:",
        "SUCCESS" if gradient_match else "FAILED"
    )

    print(
        "Gradient equivalence:",
        "SUCCESS" if gradient_match else "FAILED"
    )

    # ------------------------------------------------
    # D. Verify optimizer update
    # ------------------------------------------------

    print("\n" + "=" * 65)
    print("D. Optimizer Update")
    print("=" * 65)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR
    )

    parameter = next(model.parameters())

    before = parameter.detach().clone()

    # Exactly one optimizer update after both micro batches.
    optimizer.step()

    after = parameter.detach()

    parameter_difference = (
        after - before
    ).abs().max().item()

    print("Optimizer steps: 1")
    print("Max parameter difference:", parameter_difference)

    update_success = parameter_difference > 0

    print(
        "Parameter update:",
        "SUCCESS" if update_success else "FAILED"
    )

    # ------------------------------------------------
    # E. Save report
    # ------------------------------------------------

    result = {
        "standard_batch": 2,
        "micro_batch": 1,
        "accumulation_steps": 2,
        "effective_batch": 2,
        "total_supervised_tokens": total_tokens,
        "standard_loss": loss_a_value,
        "accumulated_loss": weighted_loss_b,
        "gradient_a": stats_a,
        "gradient_b": stats_b,
        "gradient_max_abs_difference": global_max_diff,
        "gradient_max_relative_difference": global_max_relative_diff,
        "gradient_relative_l2_error": relative_l2_error,
        "gradient_cosine_similarity": cosine_similarity,
        "loss_relative_error": loss_relative_error,
        "loss_match": loss_match,
        "failed_parameter_tensors": len(failed),
        "gradient_match": gradient_match,
        "optimizer_steps": 1,
        "parameter_difference": parameter_difference,
        "update_success": update_success,
        "status": (
            "SUCCESS"
            if gradient_match and loss_match and update_success
            else "FAILED"
        )
    }

    os.makedirs("runs", exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("FINAL RESULT")
    print("=" * 65)
    print("Gradient equivalence:", gradient_match)
    print("Optimizer update:", update_success)
    print("Final status:", result["status"])
    print("Saved:", OUTPUT_PATH)

    del gradients_a, gradients_b, optimizer, model, batch

    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
