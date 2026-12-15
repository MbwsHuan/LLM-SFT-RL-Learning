import os
import gc
import json
import math
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM


# ============================================================
# 18. AdamW Update Difference Diagnosis
# ============================================================
# This is a NEW diagnostic experiment.
# It does not modify scripts 16 or 17.
#
# It recomputes the same two-sample comparison as script 17,
# then diagnoses update differences by parameter tensor/layer,
# gradient magnitude, coordinate thresholds, and weight decay.
# ============================================================

MODEL_PATH = os.path.expanduser("~/Levi/models/Qwen2.5-0.5B-Instruct")
DATA_PATH = "runs/real_batch_selected_samples.jsonl"
OUTPUT_PATH = "runs/adamw_difference_diagnosis.json"

DEVICE = "cuda:0"
PAD_ID = 151643
MAX_LENGTH = 512
SAMPLE_IDS = [132, 411]

LR = 2e-5
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 0.01

CHUNK_SIZE = 1_000_000
UPDATE_DIFF_THRESHOLDS = [1e-6, 1e-5, 1e-4]

# Gradient magnitude bins used to test whether small-gradient
# coordinates contribute disproportionately to update differences.
GRADIENT_BINS = [
    (0.0, 1e-8, "|gA| < 1e-8"),
    (1e-8, 1e-6, "1e-8 <= |gA| < 1e-6"),
    (1e-6, 1e-4, "1e-6 <= |gA| < 1e-4"),
    (1e-4, 1e-2, "1e-4 <= |gA| < 1e-2"),
    (1e-2, float("inf"), "|gA| >= 1e-2"),
]


def load_samples():
    by_id = {}
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            by_id[item["sample_id"]] = item

    missing = [sid for sid in SAMPLE_IDS if sid not in by_id]
    if missing:
        raise RuntimeError(f"Missing sample IDs: {missing}")

    return [by_id[sid] for sid in SAMPLE_IDS]


def make_batch(samples):
    all_ids, all_masks, all_labels = [], [], []

    for sample in samples:
        ids = sample["input_ids"]
        labels = sample["labels"]

        if len(ids) != len(labels):
            raise ValueError("input_ids and labels lengths differ")
        if len(ids) > MAX_LENGTH:
            raise ValueError(
                f"Sample length {len(ids)} exceeds MAX_LENGTH={MAX_LENGTH}"
            )

        pad = MAX_LENGTH - len(ids)
        all_ids.append(ids + [PAD_ID] * pad)
        all_masks.append([1] * len(ids) + [0] * pad)
        all_labels.append(labels + [-100] * pad)

    return {
        "input_ids": torch.tensor(
            all_ids, dtype=torch.long, device=DEVICE
        ),
        "attention_mask": torch.tensor(
            all_masks, dtype=torch.long, device=DEVICE
        ),
        "labels": torch.tensor(
            all_labels, dtype=torch.long, device=DEVICE
        ),
    }


def supervised_token_count(labels):
    # CausalLM shifts labels internally; label position 0 is not scored.
    return int((labels[:, 1:] != -100).sum().item())


def capture_gradients(model):
    return {
        name: parameter.grad.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def layer_group(parameter_name):
    name = parameter_name.lower()

    if "embed_tokens" in name or "wte" in name:
        return "Embedding"
    if "lm_head" in name:
        return "LM Head"
    if "self_attn" in name or "attention" in name or ".attn." in name:
        return "Attention"
    if "mlp" in name or "feed_forward" in name:
        return "MLP"
    if "layernorm" in name or ".norm" in name or "ln_" in name:
        return "Normalization"
    return "Other"


def make_adamw(live_model):
    return torch.optim.AdamW(
        live_model.parameters(),
        lr=LR,
        betas=BETAS,
        eps=EPS,
        weight_decay=WEIGHT_DECAY,
        foreach=False,
    )


def apply_update_and_snapshot(model, initial_state, gradients, label):
    print("\n" + "=" * 65)
    print(label)
    print("=" * 65)

    model.load_state_dict(initial_state, strict=True)
    model.zero_grad(set_to_none=True)

    optimizer = make_adamw(model)

    loaded = 0
    for name, parameter in model.named_parameters():
        if name in gradients:
            parameter.grad = gradients[name].to(
                device=parameter.device,
                dtype=parameter.dtype,
            )
            loaded += 1
        else:
            parameter.grad = None

    if loaded != len(gradients):
        raise RuntimeError(
            f"Loaded {loaded} gradients, expected {len(gradients)}"
        )

    optimizer.step()

    # Keep one updated parameter snapshot on CPU. The second run is
    # compared online and is not retained as a second full snapshot.
    updated = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
    }

    print("Gradient tensors loaded:", loaded)
    print("Optimizer steps: 1")
    print("Updated parameters copied to CPU.")

    optimizer.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()

    return updated


def add_chunk_statistics(
    grad_a,
    grad_b,
    update_a,
    update_b,
    initial_parameter,
    aggregate,
):
    """
    Process flattened chunks to limit temporary memory.

    AdamW parameter update:
      delta = adaptive_update + decoupled_weight_decay_update

    For identical initial parameters and identical weight decay,
    the decay term is the same in both experiments:
      decay_delta = -lr * weight_decay * theta_0

    Therefore, the difference between total updates should equal
    the difference between adaptive updates, up to numerical effects.
    """

    g_a = grad_a.reshape(-1)
    g_b = grad_b.reshape(-1)
    u_a = update_a.reshape(-1)
    u_b = update_b.reshape(-1)
    p0 = initial_parameter.reshape(-1)

    for start in range(0, g_a.numel(), CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, g_a.numel())

        ga = g_a[start:end].double()
        gb = g_b[start:end].double()
        ua = u_a[start:end].double()
        ub = u_b[start:end].double()
        p = p0[start:end].double()

        diff = ua - ub
        abs_diff = diff.abs()
        abs_ga = ga.abs()

        aggregate["numel"] += end - start
        aggregate["diff_sq"] += diff.square().sum().item()
        aggregate["update_a_sq"] += ua.square().sum().item()
        aggregate["update_b_sq"] += ub.square().sum().item()
        aggregate["dot"] += (ua * ub).sum().item()
        aggregate["max_abs_diff"] = max(
            aggregate["max_abs_diff"],
            abs_diff.max().item(),
        )

        for threshold in UPDATE_DIFF_THRESHOLDS:
            aggregate["threshold_counts"][str(threshold)] += int(
                (abs_diff > threshold).sum().item()
            )

        # Separate the decoupled weight-decay component.
        decay = -LR * WEIGHT_DECAY * p
        adaptive_a = ua - decay
        adaptive_b = ub - decay
        adaptive_diff = adaptive_a - adaptive_b

        aggregate["decay_sq"] += decay.square().sum().item()
        aggregate["adaptive_a_sq"] += adaptive_a.square().sum().item()
        aggregate["adaptive_b_sq"] += adaptive_b.square().sum().item()
        aggregate["adaptive_diff_sq"] += (
            adaptive_diff.square().sum().item()
        )
        aggregate["decay_difference_max"] = max(
            aggregate["decay_difference_max"],
            0.0,  # Identical p0 and decay hyperparameters by construction.
        )

        for low, high, label in GRADIENT_BINS:
            if math.isinf(high):
                mask = abs_ga >= low
            else:
                mask = (abs_ga >= low) & (abs_ga < high)

            count = int(mask.sum().item())
            if count:
                key = label
                aggregate["gradient_bins"][key]["count"] += count
                aggregate["gradient_bins"][key]["diff_abs_sum"] += (
                    abs_diff[mask].sum().item()
                )
                aggregate["gradient_bins"][key]["diff_sq_sum"] += (
                    diff[mask].square().sum().item()
                )
                aggregate["gradient_bins"][key]["grad_abs_sum"] += (
                    abs_ga[mask].sum().item()
                )


def empty_aggregate():
    return {
        "numel": 0,
        "diff_sq": 0.0,
        "update_a_sq": 0.0,
        "update_b_sq": 0.0,
        "dot": 0.0,
        "max_abs_diff": 0.0,
        "threshold_counts": {
            str(t): 0 for t in UPDATE_DIFF_THRESHOLDS
        },
        "decay_sq": 0.0,
        "adaptive_a_sq": 0.0,
        "adaptive_b_sq": 0.0,
        "adaptive_diff_sq": 0.0,
        "decay_difference_max": 0.0,
        "gradient_bins": {
            label: {
                "count": 0,
                "diff_abs_sum": 0.0,
                "diff_sq_sum": 0.0,
                "grad_abs_sum": 0.0,
            }
            for _, _, label in GRADIENT_BINS
        },
    }


def summarize_aggregate(agg):
    update_a_norm = math.sqrt(agg["update_a_sq"])
    update_b_norm = math.sqrt(agg["update_b_sq"])
    relative_l2 = math.sqrt(
        agg["diff_sq"] / (agg["update_a_sq"] + 1e-30)
    )
    cosine = agg["dot"] / (
        update_a_norm * update_b_norm + 1e-30
    )

    bins = {}
    for label, item in agg["gradient_bins"].items():
        count = item["count"]
        bins[label] = {
            "coordinates": count,
            "mean_absolute_update_difference": (
                item["diff_abs_sum"] / count if count else None
            ),
            "rms_update_difference": (
                math.sqrt(item["diff_sq_sum"] / count)
                if count else None
            ),
            "mean_absolute_gradient_a": (
                item["grad_abs_sum"] / count if count else None
            ),
        }

    threshold_fractions = {
        threshold: {
            "count": count,
            "fraction": count / max(agg["numel"], 1),
        }
        for threshold, count in agg["threshold_counts"].items()
    }

    return {
        "parameter_coordinates": agg["numel"],
        "update_norm_a": update_a_norm,
        "update_norm_b": update_b_norm,
        "update_difference_l2_norm": math.sqrt(agg["diff_sq"]),
        "update_difference_squared_norm": agg["diff_sq"],
        "max_absolute_update_difference": agg["max_abs_diff"],
        "relative_l2_error": relative_l2,
        "cosine_similarity": cosine,
        "coordinates_above_update_difference_thresholds": (
            threshold_fractions
        ),
        "weight_decay_component_norm": math.sqrt(agg["decay_sq"]),
        "adaptive_update_norm_a": math.sqrt(agg["adaptive_a_sq"]),
        "adaptive_update_norm_b": math.sqrt(agg["adaptive_b_sq"]),
        "adaptive_update_difference_norm": math.sqrt(
            agg["adaptive_diff_sq"]
        ),
        "max_weight_decay_component_difference": (
            agg["decay_difference_max"]
        ),
        "gradient_magnitude_bins": bins,
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    os.makedirs("runs", exist_ok=True)

    print("=" * 70)
    print("18. AdamW Update Difference Diagnosis")
    print("=" * 70)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    # --------------------------------------------------------
    # 1. Load the exact samples used by script 17.
    # --------------------------------------------------------
    samples = load_samples()
    print("\n[1] Samples")
    for x in samples:
        print(
            f"ID={x['sample_id']} | Total={x['total_length']} | "
            f"Prompt={x['prompt_length']} | Answer={x['answer_length']}"
        )

    batch = make_batch(samples)
    total_tokens = supervised_token_count(batch["labels"])
    print("Effective supervised tokens:", total_tokens)

    # --------------------------------------------------------
    # 2. Load model and preserve identical initial parameters.
    # --------------------------------------------------------
    print("\n[2] Loading Model")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).to(DEVICE)
    model.eval()
    model.config.use_cache = False

    initial_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    # Reuse the parameter tensors already held in initial_state.
    # This avoids a second full CPU copy of the 0.5B model parameters.
    initial_parameters = {
        name: initial_state[name]
        for name, _ in model.named_parameters()
    }
    print("Full initial state saved.")

    # --------------------------------------------------------
    # 3. Recompute Standard Batch gradients.
    # --------------------------------------------------------
    print("\n[3] Standard Batch=2 gradients")
    model.zero_grad(set_to_none=True)
    output_a = model(**batch, use_cache=False)
    loss_a = output_a.loss.item()
    output_a.loss.backward()
    gradients_a = capture_gradients(model)
    del output_a
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 4. Recompute token-weighted accumulated gradients.
    # --------------------------------------------------------
    print("\n[4] Micro Batch=1, Accumulation=2 gradients")
    gradients_b = None
    losses_b = []
    counts_b = []

    for index, sample in enumerate(samples):
        micro = make_batch([sample])
        count = supervised_token_count(micro["labels"])
        output = model(**micro, use_cache=False)
        micro_loss = output.loss
        weight = count / total_tokens

        print(
            f"Micro batch {index + 1}: "
            f"supervised_tokens={count}, "
            f"loss={micro_loss.item():.8f}, "
            f"weight={weight:.6f}"
        )

        (micro_loss * weight).backward()
        losses_b.append(micro_loss.item())
        counts_b.append(count)

        del output, micro_loss, micro
        gc.collect()
        torch.cuda.empty_cache()

    gradients_b = capture_gradients(model)
    loss_b = sum(
        loss * count / total_tokens
        for loss, count in zip(losses_b, counts_b)
    )
    model.zero_grad(set_to_none=True)

    print("Standard batch loss:", loss_a)
    print("Accumulated loss:", loss_b)
    print("Loss absolute difference:", abs(loss_a - loss_b))

    # --------------------------------------------------------
    # 5. Run A update and retain only A's updated parameter copy.
    # --------------------------------------------------------
    parameters_a = apply_update_and_snapshot(
        model,
        initial_state,
        gradients_a,
        "A. Standard Batch=2 AdamW update",
    )

    # --------------------------------------------------------
    # 6. Restore initial state and run B update.
    #    Compare B against A online, parameter tensor by tensor.
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("B. Accumulated-gradient AdamW update and diagnosis")
    print("=" * 70)

    model.load_state_dict(initial_state, strict=True)
    model.zero_grad(set_to_none=True)

    optimizer = make_adamw(model)

    for name, parameter in model.named_parameters():
        if name in gradients_b:
            parameter.grad = gradients_b[name].to(
                device=parameter.device,
                dtype=parameter.dtype,
            )
        else:
            parameter.grad = None

    optimizer.step()

    global_agg = empty_aggregate()
    group_aggs = defaultdict(empty_aggregate)
    tensor_rows = []

    parameter_map = dict(model.named_parameters())

    for index, (name, parameter) in enumerate(parameter_map.items(), 1):
        if name not in parameters_a:
            raise RuntimeError(f"Missing A parameter snapshot: {name}")
        if name not in gradients_a or name not in gradients_b:
            continue

        p0 = initial_parameters[name]
        pa = parameters_a[name]
        pb = parameter.detach().cpu()

        update_a = pa - p0
        update_b = pb - p0

        local = empty_aggregate()
        add_chunk_statistics(
            gradients_a[name],
            gradients_b[name],
            update_a,
            update_b,
            p0,
            local,
        )
        add_chunk_statistics(
            gradients_a[name],
            gradients_b[name],
            update_a,
            update_b,
            p0,
            global_agg,
        )

        group = layer_group(name)
        add_chunk_statistics(
            gradients_a[name],
            gradients_b[name],
            update_a,
            update_b,
            p0,
            group_aggs[group],
        )

        summary = summarize_aggregate(local)
        tensor_rows.append({
            "parameter": name,
            "layer_group": group,
            **summary,
        })

        if index % 40 == 0:
            print(f"Diagnosed {index}/{len(parameter_map)} parameter tensors")

        del p0, pa, pb, update_a, update_b, local, summary

    optimizer.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # 7. Rank parameter tensors by contribution to squared error.
    # --------------------------------------------------------
    # Rank by absolute contribution to the global squared update error,
    # not by per-tensor relative error (which can over-rank tiny tensors).
    tensor_rows.sort(
        key=lambda row: row["update_difference_squared_norm"],
        reverse=True,
    )

    group_results = {
        group: summarize_aggregate(agg)
        for group, agg in group_aggs.items()
    }
    global_result = summarize_aggregate(global_agg)

    print("\n" + "=" * 70)
    print("GLOBAL UPDATE DIFFERENCE")
    print("=" * 70)
    for key, value in global_result.items():
        if key != "gradient_magnitude_bins":
            print(f"{key}: {value}")

    print("\n" + "=" * 70)
    print("LAYER GROUP SUMMARY")
    print("=" * 70)
    for group, result in group_results.items():
        print(
            f"{group:18s} | "
            f"Relative L2={result['relative_l2_error']:.8e} | "
            f"Cosine={result['cosine_similarity']:.10f} | "
            f"Max diff={result['max_absolute_update_difference']:.8e}"
        )

    print("\n" + "=" * 70)
    print("TOP 20 PARAMETER TENSORS BY CONTRIBUTION TO UPDATE ERROR")
    print("=" * 70)
    for row in tensor_rows[:20]:
        print(
            f"Diff L2={row['update_difference_l2_norm']:.8e} | "
            f"Rel L2={row['relative_l2_error']:.8e} | "
            f"{row['layer_group']:16s} | {row['parameter']}"
        )

    print("\n" + "=" * 70)
    print("UPDATE DIFFERENCE BY GRADIENT MAGNITUDE")
    print("=" * 70)
    for label, values in global_result["gradient_magnitude_bins"].items():
        print(
            f"{label:30s} | "
            f"N={values['coordinates']} | "
            f"Mean |deltaA-deltaB|="
            f"{values['mean_absolute_update_difference']}"
        )

    print("\n" + "=" * 70)
    print("WEIGHT DECAY INTERPRETATION")
    print("=" * 70)
    print(
        "Weight decay component norm:",
        global_result["weight_decay_component_norm"],
    )
    print(
        "Adaptive update difference norm:",
        global_result["adaptive_update_difference_norm"],
    )
    print(
        "Max weight-decay component difference:",
        global_result["max_weight_decay_component_difference"],
    )
    print(
        "Because both runs use identical initial parameters and identical "
        "weight decay, the decoupled decay component is common to both. "
        "It should not explain their update difference."
    )

    # --------------------------------------------------------
    # 8. Save detailed JSON report.
    # --------------------------------------------------------
    result = {
        "experiment": "AdamW update difference diagnosis",
        "source_experiment": "17_adamw_update_equivalence.py",
        "model": MODEL_PATH,
        "data_path": DATA_PATH,
        "sample_ids": SAMPLE_IDS,
        "device": torch.cuda.get_device_name(0),
        "dtype": "float32",
        "max_length": MAX_LENGTH,
        "total_supervised_tokens": total_tokens,
        "adamw_config": {
            "lr": LR,
            "betas": list(BETAS),
            "eps": EPS,
            "weight_decay": WEIGHT_DECAY,
            "optimizer_steps_each": 1,
        },
        "loss": {
            "standard_batch": loss_a,
            "accumulated": loss_b,
            "absolute_difference": abs(loss_a - loss_b),
        },
        "global": global_result,
        "layer_groups": group_results,
        "top_20_parameter_tensors": tensor_rows[:20],
        "all_parameter_tensors": tensor_rows,
        "interpretation": {
            "same_initial_parameters": True,
            "same_adamw_hyperparameters": True,
            "same_weight_decay_component": True,
            "weight_decay_is_expected_to_explain_update_difference": False,
        },
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("DIAGNOSTIC COMPLETED")
    print("=" * 70)
    print("Saved:", OUTPUT_PATH)
    print("Parameter tensors diagnosed:", len(tensor_rows))

    # Cleanup
    del (
        gradients_a,
        gradients_b,
        parameters_a,
        initial_state,
        initial_parameters,
        model,
        batch,
        parameter_map,
    )
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
