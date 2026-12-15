import os
import gc
import json
import math
import torch
from transformers import AutoModelForCausalLM

MODEL_PATH = os.path.expanduser("~/Levi/models/Qwen2.5-0.5B-Instruct")
DATA_PATH = "runs/real_batch_selected_samples.jsonl"
OUTPUT_PATH = "runs/adamw_update_equivalence.json"

DEVICE = "cuda:0"
PAD_ID = 151643
MAX_LENGTH = 512
SAMPLE_IDS = [132, 411]

LR = 2e-5
BETAS = (0.9, 0.999)
EPS = 1e-8
WEIGHT_DECAY = 0.01

# Provisional numerical diagnostic thresholds for this FP32 experiment.
ADAMW_REL_L2_TOL = 1e-3
ADAMW_COS_TOL = 0.9999


def load_samples():
    by_id = {}
    with open(DATA_PATH, encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            by_id[x["sample_id"]] = x
    missing = [i for i in SAMPLE_IDS if i not in by_id]
    if missing:
        raise RuntimeError(f"Missing sample IDs: {missing}")
    return [by_id[i] for i in SAMPLE_IDS]


def make_batch(samples):
    ids, masks, labels = [], [], []
    for x in samples:
        token_ids = x["input_ids"]
        target = x["labels"]
        if len(token_ids) != len(target):
            raise ValueError("input_ids and labels lengths differ")
        if len(token_ids) > MAX_LENGTH:
            raise ValueError(
                f"Sample length {len(token_ids)} exceeds {MAX_LENGTH}"
            )
        pad = MAX_LENGTH - len(token_ids)
        ids.append(token_ids + [PAD_ID] * pad)
        masks.append([1] * len(token_ids) + [0] * pad)
        labels.append(target + [-100] * pad)

    return {
        "input_ids": torch.tensor(ids, dtype=torch.long, device=DEVICE),
        "attention_mask": torch.tensor(masks, dtype=torch.long, device=DEVICE),
        "labels": torch.tensor(labels, dtype=torch.long, device=DEVICE),
    }


def token_count(labels):
    # The causal LM internally shifts labels by one position.
    return int((labels[:, 1:] != -100).sum().item())


def get_gradients(model):
    return {
        name: p.grad.detach().cpu().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }


def gradient_stats(grads):
    sum_sq, max_abs, n = 0.0, 0.0, 0
    for g in grads.values():
        gd = g.double()
        sum_sq += gd.square().sum().item()
        max_abs = max(max_abs, gd.abs().max().item())
        n += g.numel()
    return {
        "gradient_tensor_count": len(grads),
        "gradient_parameter_count": n,
        "gradient_l2_norm": math.sqrt(sum_sq),
        "gradient_max_abs": max_abs,
    }


def compare_gradients(ga_dict, gb_dict):
    if ga_dict.keys() != gb_dict.keys():
        raise RuntimeError("Gradient parameter sets differ")

    diff_sq, ref_sq, dot = 0.0, 0.0, 0.0
    max_abs, max_rel = 0.0, 0.0
    nonfinite = []

    for name in ga_dict:
        a = ga_dict[name].double()
        b = gb_dict[name].double()
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            nonfinite.append(name)
            continue
        d = a - b
        md = d.abs().max().item()
        max_abs = max(max_abs, md)
        max_rel = max(max_rel, md / (a.abs().max().item() + 1e-12))
        diff_sq += d.square().sum().item()
        ref_sq += a.square().sum().item()
        dot += (a * b).sum().item()

    norm_a = math.sqrt(ref_sq)
    norm_b = math.sqrt(sum(
        g.double().square().sum().item()
        for g in gb_dict.values() if torch.isfinite(g).all()
    ))
    return {
        "max_absolute_difference": max_abs,
        "max_relative_difference": max_rel,
        "relative_l2_error": math.sqrt(diff_sq / (ref_sq + 1e-30)),
        "cosine_similarity": dot / (norm_a * norm_b + 1e-30),
        "non_finite_tensors": len(nonfinite),
        "non_finite_names": nonfinite,
    }


def run_adamw_update(model, initial_state, gradients, label):
    print("\n" + "=" * 65)
    print(label)
    print("=" * 65)

    # Both runs restore exactly the same complete state_dict.
    model.load_state_dict(initial_state, strict=True)
    model.zero_grad(set_to_none=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        betas=BETAS,
        eps=EPS,
        weight_decay=WEIGHT_DECAY,
        foreach=False,
    )

    loaded = 0
    for name, p in model.named_parameters():
        if name in gradients:
            p.grad = gradients[name].to(device=p.device, dtype=p.dtype)
            loaded += 1
        else:
            p.grad = None

    if loaded != len(gradients):
        raise RuntimeError("Not all saved gradients were loaded")

    print("Optimizer: AdamW")
    print("LR:", LR, "| Betas:", BETAS, "| Epsilon:", EPS)
    print("Weight decay:", WEIGHT_DECAY)
    print("Gradient tensors loaded:", loaded)

    optimizer.step()  # Exactly one optimizer step.

    updated = {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
    }
    print("Optimizer steps: 1")
    print("Updated parameter snapshot saved.")

    optimizer.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return updated


def compare_updates(initial_state, params_a, params_b):
    diff_sq, a_sq, b_sq, dot = 0.0, 0.0, 0.0, 0.0
    max_diff = 0.0
    nonfinite = []

    if params_a.keys() != params_b.keys():
        raise RuntimeError("Updated parameter sets differ")

    for name in params_a:
        p0 = initial_state[name].double()
        ua = params_a[name].double() - p0
        ub = params_b[name].double() - p0

        if not torch.isfinite(ua).all() or not torch.isfinite(ub).all():
            nonfinite.append(name)
            continue

        d = ua - ub
        max_diff = max(max_diff, d.abs().max().item())
        diff_sq += d.square().sum().item()
        a_sq += ua.square().sum().item()
        b_sq += ub.square().sum().item()
        dot += (ua * ub).sum().item()

    norm_a, norm_b = math.sqrt(a_sq), math.sqrt(b_sq)
    rel_l2 = math.sqrt(diff_sq / (a_sq + 1e-30))
    cosine = dot / (norm_a * norm_b + 1e-30)
    both_updated = norm_a > 0 and norm_b > 0
    finite = len(nonfinite) == 0
    equivalent = (
        both_updated and finite
        and rel_l2 <= ADAMW_REL_L2_TOL
        and cosine >= ADAMW_COS_TOL
    )

    return {
        "update_norm_a": norm_a,
        "update_norm_b": norm_b,
        "max_parameter_difference": max_diff,
        "relative_l2_error": rel_l2,
        "cosine_similarity": cosine,
        "non_finite_parameter_tensors": len(nonfinite),
        "non_finite_parameter_names": nonfinite,
        "both_updated": both_updated,
        "finite": finite,
        "equivalent_under_configured_tolerance": equivalent,
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    os.makedirs("runs", exist_ok=True)
    print("=" * 65)
    print("10.6 AdamW Optimizer Update Equivalence")
    print("=" * 65)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)

    samples = load_samples()
    print("\n[1] Samples")
    for x in samples:
        print(
            f"ID={x['sample_id']} | Total={x['total_length']} | "
            f"Prompt={x['prompt_length']} | Answer={x['answer_length']}"
        )

    batch = make_batch(samples)
    total_tokens = token_count(batch["labels"])
    print("Total supervised tokens:", total_tokens)

    print("\n[2] Loading Model")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).to(DEVICE)
    model.eval()  # Disable dropout; autograd remains enabled.
    model.config.use_cache = False
    print("Model:", model.__class__.__name__)
    print("Training mode:", model.training)

    # Save the FULL state_dict (parameters and buffers), not just named_parameters.
    initial_state = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }
    print("Full initial state saved.")

    # A. Standard Batch=2
    print("\n[3] A. Standard Batch=2")
    model.zero_grad(set_to_none=True)
    out_a = model(**batch, use_cache=False)
    loss_a_value = out_a.loss.item()
    print("Loss A:", loss_a_value)
    out_a.loss.backward()
    gradients_a = get_gradients(model)
    stats_a = gradient_stats(gradients_a)
    print("Gradient L2:", stats_a["gradient_l2_norm"])
    print("Gradient max abs:", stats_a["gradient_max_abs"])
    del out_a
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()

    # B. Micro Batch=1, Accumulation=2, token-weighted.
    print("\n[4] B. Micro Batch=1, Accumulation=2")
    losses_b, counts_b = [], []
    for i, sample in enumerate(samples):
        micro = make_batch([sample])
        count = token_count(micro["labels"])
        out = model(**micro, use_cache=False)
        micro_loss = out.loss
        weight = count / total_tokens
        print(
            f"Micro Batch {i+1} | Tokens={count} | "
            f"Loss={micro_loss.item():.8f} | Weight={weight:.6f}"
        )
        (micro_loss * weight).backward()
        losses_b.append(micro_loss.item())
        counts_b.append(count)
        del out, micro_loss, micro
        gc.collect()
        torch.cuda.empty_cache()

    gradients_b = get_gradients(model)
    stats_b = gradient_stats(gradients_b)
    loss_b_value = sum(
        loss * count / total_tokens
        for loss, count in zip(losses_b, counts_b)
    )
    print("Accumulated loss:", loss_b_value)
    print("Gradient L2:", stats_b["gradient_l2_norm"])
    print("Gradient max abs:", stats_b["gradient_max_abs"])
    model.zero_grad(set_to_none=True)

    # C. Gradient equivalence.
    print("\n[5] C. Gradient Comparison")
    grad_cmp = compare_gradients(gradients_a, gradients_b)
    loss_rel_error = abs(loss_a_value - loss_b_value) / (
        abs(loss_a_value) + 1e-30
    )
    loss_match = loss_rel_error <= 1e-6
    gradient_match = (
        grad_cmp["non_finite_tensors"] == 0
        and grad_cmp["relative_l2_error"] <= 1e-4
        and grad_cmp["cosine_similarity"] >= 0.999999
    )
    print("Loss relative error:", loss_rel_error)
    print("Loss equivalence:", loss_match)
    print("Max absolute gradient difference:",
          grad_cmp["max_absolute_difference"])
    print("Max relative gradient difference:",
          grad_cmp["max_relative_difference"])
    print("Gradient relative L2 error:", grad_cmp["relative_l2_error"])
    print("Gradient cosine similarity:", grad_cmp["cosine_similarity"])
    print("Non-finite gradient tensors:", grad_cmp["non_finite_tensors"])
    print("Gradient equivalence:", gradient_match)

    # D. Two independent AdamW updates from the same initial state.
    params_a = run_adamw_update(
        model, initial_state, gradients_a,
        "D. Experiment A: Standard Batch=2"
    )
    params_b = run_adamw_update(
        model, initial_state, gradients_b,
        "E. Experiment B: Micro Batch=1, Accumulation=2"
    )

    # F. Compare resulting update vectors.
    print("\n[6] F. AdamW Update Comparison")
    adamw_cmp = compare_updates(initial_state, params_a, params_b)
    for key, value in adamw_cmp.items():
        if not key.endswith("_names"):
            print(f"{key}: {value}")

    result = {
        "experiment": "AdamW optimizer update equivalence",
        "model": MODEL_PATH,
        "data_path": DATA_PATH,
        "sample_ids": SAMPLE_IDS,
        "device": torch.cuda.get_device_name(0),
        "dtype": "float32",
        "standard_batch": 2,
        "micro_batch": 1,
        "accumulation_steps": 2,
        "effective_batch": 2,
        "max_length": MAX_LENGTH,
        "total_supervised_tokens": total_tokens,
        "standard_loss": loss_a_value,
        "accumulated_loss": loss_b_value,
        "loss_relative_error": loss_rel_error,
        "loss_match": loss_match,
        "gradient_a": stats_a,
        "gradient_b": stats_b,
        "gradient_comparison": grad_cmp,
        "gradient_match": gradient_match,
        "adamw_config": {
            "lr": LR,
            "betas": list(BETAS),
            "eps": EPS,
            "weight_decay": WEIGHT_DECAY,
            "optimizer_steps_a": 1,
            "optimizer_steps_b": 1,
            "relative_l2_tolerance": ADAMW_REL_L2_TOL,
            "cosine_similarity_tolerance": ADAMW_COS_TOL,
        },
        "adamw_comparison": adamw_cmp,
        # COMPLETED means both optimizer runs executed and were finite.
        # Equivalence is reported separately and must be inspected.
        "status": (
            "COMPLETED"
            if adamw_cmp["both_updated"] and adamw_cmp["finite"]
            else "FAILED"
        ),
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("FINAL RESULT")
    print("=" * 65)
    print("Loss equivalence:", loss_match)
    print("Gradient equivalence:", gradient_match)
    print("Both AdamW updates completed:", adamw_cmp["both_updated"])
    print("AdamW finite:", adamw_cmp["finite"])
    print(
        "AdamW equivalence under configured tolerance:",
        adamw_cmp["equivalent_under_configured_tolerance"]
    )
    print("Final status:", result["status"])
    print("Saved:", OUTPUT_PATH)

    del (
        gradients_a, gradients_b, params_a, params_b,
        initial_state, model, batch
    )
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
