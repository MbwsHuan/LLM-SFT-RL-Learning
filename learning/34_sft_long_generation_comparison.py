
"""
11.14.3 - Long Generation Comparison

Base vs SFT
Same 8 prompts as experiment 33
Greedy decoding
max_new_tokens = 512

Reads:
    learning/33_sft_generation_comparison.py
    runs/sft_generation_comparison.json

Writes:
    runs/sft_long_generation_comparison.json
    runs/sft_long_generation_comparison.txt

No training. No checkpoint modifications.
"""

import gc
import importlib.util
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path.home() / "Levi"
TRL = ROOT / "trl"

MODEL_PATH = ROOT / "models/Qwen2.5-0.5B-Instruct"

BEST_PATH = (
    ROOT / "checkpoints/sft/full_training/best_model.pt"
)

SOURCE_33 = TRL / "learning/33_sft_generation_comparison.py"
REPORT_33 = TRL / "runs/sft_generation_comparison.json"

REPORT_34 = TRL / "runs/sft_long_generation_comparison.json"
TEXT_34 = TRL / "runs/sft_long_generation_comparison.txt"

SEED = 42
MAX_NEW_TOKENS = 512
DEVICE = torch.device("cuda:0")


# ============================================================
# 2. Load original prompts and verify consistency
# ============================================================

def load_prompts():

    if not SOURCE_33.is_file():
        raise FileNotFoundError(SOURCE_33)

    if not REPORT_33.is_file():
        raise FileNotFoundError(REPORT_33)

    spec = importlib.util.spec_from_file_location(
        "sft_experiment_33",
        str(SOURCE_33)
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot import experiment 33")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    prompts = module.PROMPTS

    with open(REPORT_33, encoding="utf-8") as f:
        old_report = json.load(f)

    old_comparisons = old_report["comparisons"]

    if len(prompts) != 8 or len(old_comparisons) != 8:
        raise RuntimeError("Expected exactly 8 prompts")

    for new, old in zip(prompts, old_comparisons):

        if new["id"] != old["id"]:
            raise RuntimeError(
                f"Prompt ID mismatch: {new['id']}"
            )

        if new["prompt"] != old["prompt"]:
            raise RuntimeError(
                f"Prompt content changed: {new['id']}"
            )

    print("[CHECK] Original prompts: IDENTICAL")

    return prompts, old_report


# ============================================================
# 3. Model loading
# ============================================================

def load_base():

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.float32,
        low_cpu_mem_usage=True
    ).to(DEVICE)

    model.config.use_cache = True
    model.eval()

    return model


def load_sft():

    model = load_base()

    state_dict = torch.load(
        BEST_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    del state_dict
    gc.collect()

    model.config.use_cache = True
    model.eval()

    return model


# ============================================================
# 4. Generation and finish-reason tracking
# ============================================================

@torch.inference_mode()
def generate_all(model, tokenizer, prompts, name):

    model.eval()

    eos_ids = model.generation_config.eos_token_id

    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id

    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    eos_ids = set(eos_ids)

    results = []

    torch.cuda.reset_peak_memory_stats(DEVICE)
    torch.cuda.synchronize(DEVICE)

    total_start = time.perf_counter()

    print("\n" + "=" * 78)
    print("MODEL:", name)
    print("=" * 78)

    for idx, item in enumerate(prompts, 1):

        messages = [
            {
                "role": "user",
                "content": item["prompt"]
            }
        ]

        input_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(DEVICE)

        attention_mask = torch.ones_like(input_ids)

        input_count = input_ids.shape[1]

        torch.cuda.synchronize(DEVICE)
        start = time.perf_counter()

        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=sorted(eos_ids)
        )

        torch.cuda.synchronize(DEVICE)
        elapsed = time.perf_counter() - start

        new_ids = output[0, input_count:]
        token_count = int(new_ids.numel())

        last_token = (
            int(new_ids[-1].item())
            if token_count > 0
            else None
        )

        ended_by_eos = last_token in eos_ids

        reached_limit = token_count >= MAX_NEW_TOKENS

        if ended_by_eos:
            finish_reason = "eos"
        elif reached_limit:
            finish_reason = "length"
        else:
            finish_reason = "other"

        response = tokenizer.decode(
            new_ids,
            skip_special_tokens=True
        ).strip()

        record = {
            "id": item["id"],
            "category": item["category"],
            "prompt": item["prompt"],
            "focus": item["focus"],
            "response": response,
            "input_tokens": int(input_count),
            "generated_tokens": token_count,
            "seconds": elapsed,
            "tokens_per_second": (
                token_count / elapsed
                if elapsed > 0 else None
            ),
            "finish_reason": finish_reason,
            "ended_by_eos": ended_by_eos,
            "reached_length_limit": reached_limit,
            "last_token_id": last_token
        }

        results.append(record)

        print(
            f"\n[{idx}/8] {item['id']} | "
            f"Tokens={token_count} | "
            f"Finish={finish_reason} | "
            f"Time={elapsed:.2f}s",
            flush=True
        )

        print(response, flush=True)

        del input_ids, attention_mask, output, new_ids

    torch.cuda.synchronize(DEVICE)

    total_seconds = time.perf_counter() - total_start

    peak_gib = (
        torch.cuda.max_memory_allocated(DEVICE) / 1024**3
    )

    return {
        "model": name,
        "responses": results,
        "generation_seconds": total_seconds,
        "peak_allocated_gib": peak_gib,
        "total_generated_tokens": sum(
            r["generated_tokens"] for r in results
        ),
        "eos_count": sum(
            r["ended_by_eos"] for r in results
        ),
        "length_limit_count": sum(
            r["reached_length_limit"]
            and not r["ended_by_eos"]
            for r in results
        )
    }


# ============================================================
# 5. Lightweight automatic checks
# ============================================================

def check_json(text):

    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        return {
            "valid_json": False,
            "correct_structure": False
        }

    expected = {
        "name": "李华",
        "age": 24,
        "skills": ["Python", "PyTorch"],
        "employed": False
    }

    return {
        "valid_json": True,
        "correct_structure": (
            type(obj) is dict
            and obj == expected
            and type(obj.get("age")) is int
            and type(obj.get("employed")) is bool
        )
    }


def automatic_checks(records):

    by_id = {
        x["id"]: x
        for x in records
    }

    math_text = by_id["reasoning_02"]["response"]

    technical_text = by_id["technical_06"]["response"]

    return {
        "json": check_json(
            by_id["format_03"]["response"]
        ),
        "math_mentions_16": "16" in math_text,
        "math_mentions_40": "40" in math_text,
        "technical_mentions_16": "16" in technical_text,
        "empty_responses": [
            x["id"] for x in records
            if not x["response"]
        ],
        "length_limited_tasks": [
            x["id"] for x in records
            if x["finish_reason"] == "length"
        ]
    }


# ============================================================
# 6. Pairwise comparison and report
# ============================================================

def main():

    program_start = time.perf_counter()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    if not BEST_PATH.is_file():
        raise FileNotFoundError(BEST_PATH)

    if REPORT_34.exists() or TEXT_34.exists():
        raise FileExistsError(
            "Experiment 34 report exists. "
            "Refusing to overwrite previous results."
        )

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    prompts, old_report = load_prompts()

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        use_fast=True
    )

    if tokenizer.chat_template is None:
        raise RuntimeError("Missing chat template")

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("=" * 78)
    print("11.14.3 - LONG GENERATION COMPARISON")
    print("=" * 78)

    print("GPU:", torch.cuda.get_device_name(DEVICE))
    print("Precision: FP32")
    print("Max new tokens:", MAX_NEW_TOKENS)
    print("Decoding: greedy")
    print("Prompt count:", len(prompts))

    # Base inference
    print("\n[1] Loading BASE model")

    start = time.perf_counter()
    base = load_base()
    base_load_seconds = time.perf_counter() - start

    base_result = generate_all(
        base, tokenizer, prompts, "base"
    )

    del base
    gc.collect()
    torch.cuda.empty_cache()

    # SFT inference
    print("\n[2] Loading SFT checkpoint")

    start = time.perf_counter()
    sft = load_sft()
    sft_load_seconds = time.perf_counter() - start

    sft_result = generate_all(
        sft, tokenizer, prompts, "sft"
    )

    del sft
    gc.collect()
    torch.cuda.empty_cache()

    # Generate paired records
    comparisons = []

    for base_item, sft_item in zip(
        base_result["responses"],
        sft_result["responses"]
    ):

        if base_item["id"] != sft_item["id"]:
            raise RuntimeError("Task ID mismatch")

        comparisons.append({
            "id": base_item["id"],
            "prompt": base_item["prompt"],
            "focus": base_item["focus"],
            "base_response": base_item["response"],
            "sft_response": sft_item["response"],
            "base_tokens": base_item["generated_tokens"],
            "sft_tokens": sft_item["generated_tokens"],
            "base_finish": base_item["finish_reason"],
            "sft_finish": sft_item["finish_reason"],
            "identical_output": (
                base_item["response"]
                == sft_item["response"]
            )
        })

    checks = {
        "base": automatic_checks(base_result["responses"]),
        "sft": automatic_checks(sft_result["responses"])
    }

    total_runtime = time.perf_counter() - program_start

    report = {
        "stage": "11.14.3",
        "source_experiment": "33",
        "best_checkpoint": str(BEST_PATH),
        "best_step": old_report["sft_best_step"],
        "best_validation_loss": (
            old_report["sft_best_validation_loss"]
        ),
        "seed": SEED,
        "precision": "float32",
        "decoding": "greedy",
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompt_count": len(prompts),
        "base_load_seconds": base_load_seconds,
        "sft_load_seconds": sft_load_seconds,
        "base": base_result,
        "sft": sft_result,
        "automatic_checks": checks,
        "comparisons": comparisons,
        "total_runtime_seconds": total_runtime
    }

    # Human-readable text report
    lines = []

    for item in comparisons:

        lines.append("=" * 78)
        lines.append("TASK: " + item["id"])
        lines.append("FOCUS: " + item["focus"])
        lines.append(
            f"BASE: {item['base_tokens']} tokens, "
            f"finish={item['base_finish']}"
        )
        lines.append(item["base_response"])

        lines.append(
            f"SFT: {item['sft_tokens']} tokens, "
            f"finish={item['sft_finish']}"
        )
        lines.append(item["sft_response"])
        lines.append("")

    REPORT_34.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(REPORT_34, "x", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2
        )

    with open(TEXT_34, "x", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Final summary
    print("\n" + "=" * 78)
    print("FINAL LONG-GENERATION SUMMARY")
    print("=" * 78)

    print("Prompt count:", len(prompts))
    print("Max new tokens:", MAX_NEW_TOKENS)

    print(
        "Base EOS count:",
        base_result["eos_count"]
    )

    print(
        "SFT EOS count:",
        sft_result["eos_count"]
    )

    print(
        "Base length-limit count:",
        base_result["length_limit_count"]
    )

    print(
        "SFT length-limit count:",
        sft_result["length_limit_count"]
    )

    print(
        "Base generation time:",
        round(base_result["generation_seconds"], 2),
        "s"
    )

    print(
        "SFT generation time:",
        round(sft_result["generation_seconds"], 2),
        "s"
    )

    print(
        "Base GPU peak:",
        round(base_result["peak_allocated_gib"], 3),
        "GiB"
    )

    print(
        "SFT GPU peak:",
        round(sft_result["peak_allocated_gib"], 3),
        "GiB"
    )

    print("\nAUTOMATIC CHECKS")

    print(
        json.dumps(
            checks,
            ensure_ascii=False,
            indent=2
        )
    )

    print("\nTASK FINISH STATUS")

    for item in comparisons:

        print(
            f"{item['id']:18s} | "
            f"BASE={item['base_finish']:6s} "
            f"({item['base_tokens']:3d}) | "
            f"SFT={item['sft_finish']:6s} "
            f"({item['sft_tokens']:3d})"
        )

    print("\nTotal runtime:", round(total_runtime, 2), "s")
    print("JSON report:", REPORT_34)
    print("Text report:", TEXT_34)
    print("Long generation status: SUCCESS")


if __name__ == "__main__":
    main()
