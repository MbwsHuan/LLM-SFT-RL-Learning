"""
11.14 - Base Model vs Fine-tuned SFT Model

Model:
    Qwen2.5-0.5B-Instruct

Base weights:
    ~/Levi/models/Qwen2.5-0.5B-Instruct

SFT weights:
    ~/Levi/checkpoints/sft/full_training/best_model.pt

Output:
    ~/Levi/trl/runs/sft_generation_comparison.json

Purpose:
    1. Verify best checkpoint loading
    2. Verify model weights actually changed
    3. Compare greedy generation on identical prompts
    4. Record inference time and GPU memory

No training or test-set evaluation.
"""

import gc
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path("~/Levi").expanduser()

MODEL_PATH = (
    ROOT / "models/Qwen2.5-0.5B-Instruct"
)

BEST_MODEL_PATH = (
    ROOT
    / "checkpoints/sft/full_training/best_model.pt"
)

TRAIN_REPORT_PATH = (
    ROOT
    / "trl/runs/sft_full_training/training_report.json"
)

RESULT_PATH = (
    ROOT / "trl/runs/sft_generation_comparison.json"
)

SEED = 42

MAX_NEW_TOKENS = 192

DEVICE = torch.device("cuda:0")


# ============================================================
# 2. Evaluation prompts
# ============================================================

# These are manually designed inference examples.
# They are NOT the held-out test dataset.
#
# Each example has a different evaluation target.

PROMPTS = [
    {
        "id": "instruction_01",
        "category": "instruction_following",
        "prompt": (
            "请用恰好三句话解释什么是监督微调（SFT）。"
            "第一句话说明定义，第二句话说明训练数据，"
            "第三句话说明它与预训练的区别。"
            "不要使用列表。"
        ),
        "focus": (
            "是否恰好三句话；"
            "是否覆盖定义、训练数据、与预训练的区别"
        ),
    },
    {
        "id": "reasoning_02",
        "category": "mathematical_reasoning",
        "prompt": (
            "某训练任务共有1000条样本，"
            "全局Batch Size为64。"
            "请计算完成一个Epoch需要多少次Optimizer Step，"
            "以及最后一个Batch包含多少条真实样本。"
            "请给出计算依据。"
        ),
        "focus": (
            "正确答案为16次Optimizer Step；"
            "最后一个Batch包含40条样本"
        ),
    },
    {
        "id": "format_03",
        "category": "json_format",
        "prompt": (
            "请将以下信息转换为合法JSON对象，"
            "不要输出Markdown代码块，也不要添加解释："
            "姓名：李华；年龄：24；"
            "技能：Python、PyTorch；是否在职：否。"
            "使用name、age、skills、employed作为键，"
            "年龄使用数字，技能使用数组，在职状态使用布尔值。"
        ),
        "focus": (
            "能否解析为合法JSON；"
            "键名、数字、数组及布尔值是否正确"
        ),
    },
    {
        "id": "summary_04",
        "category": "summarization",
        "prompt": (
            "阅读下面这段文字，并用不超过60个汉字总结："
            "某研究团队构建了一个多组学疾病分类模型，"
            "通过整合基因表达、DNA甲基化与miRNA数据，"
            "同时利用患者之间的相似性关系，"
            "改善不同疾病亚型的分类效果。"
            "研究人员指出，多组学互补信息有助于提升模型性能，"
            "但在部分组学数据缺失时仍可能出现性能下降。"
        ),
        "focus": (
            "是否覆盖多组学整合、患者相似性、"
            "分类目标及缺失数据局限"
        ),
    },
    {
        "id": "coding_05",
        "category": "programming",
        "prompt": (
            "请解释Python中列表和生成器的两个主要区别。"
            "然后给出一个使用生成器表达式计算"
            "1到10所有偶数平方和的Python代码示例。"
        ),
        "focus": (
            "是否正确解释惰性求值与内存使用；"
            "代码是否能够得到220"
        ),
    },
    {
        "id": "technical_06",
        "category": "machine_learning",
        "prompt": (
            "在大语言模型训练中，"
            "Gradient Accumulation与DistributedDataParallel"
            "分别解决什么问题？"
            "请说明它们的作用，并给出一个"
            "2张GPU、每卡Micro Batch为1、"
            "每卡累积8次时的全局Effective Batch Size。"
        ),
        "focus": (
            "是否区分梯度累积和分布式数据并行；"
            "全局Effective Batch Size应为16"
        ),
    },
    {
        "id": "writing_07",
        "category": "writing",
        "prompt": (
            "请写一段80字左右的中文求职自我介绍，"
            "应聘岗位为软件开发工程师。"
            "要求语言自然、专业，"
            "突出Python开发、团队协作和学习能力。"
            "不要虚构具体获奖经历。"
        ),
        "focus": (
            "是否符合岗位、字数、表达风格，"
            "以及是否避免虚构个人经历"
        ),
    },
    {
        "id": "explanation_08",
        "category": "concept_explanation",
        "prompt": (
            "请向刚接触深度学习的学生解释："
            "为什么训练Loss持续下降，"
            "验证集Loss却可能上升？"
            "请给出两个可能原因和一条改进建议。"
        ),
        "focus": (
            "是否准确解释过拟合等原因，"
            "是否提供可操作的改进建议"
        ),
    },
]


# ============================================================
# 3. Reproducibility
# ============================================================

def set_seed(seed):

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# 4. Load model
# ============================================================

def load_base_model():

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        dtype=torch.float32,
        low_cpu_mem_usage=True
    ).to(DEVICE)

    model.config.use_cache = True
    model.eval()

    return model


# ============================================================
# 5. Parameter fingerprint
# ============================================================

def inspect_parameter(model):

    # A non-embedding trainable matrix used to verify
    # that SFT changed model parameters.
    key = "model.layers.0.self_attn.q_proj.weight"

    parameters = dict(model.named_parameters())

    if key not in parameters:
        raise RuntimeError(
            "Expected parameter not found: " + key
        )

    tensor = parameters[key].detach()

    # Keep a CPU copy for exact before/after comparison.
    return {
        "name": key,
        "tensor": tensor.cpu().clone(),
        "shape": list(tensor.shape),
    }


# ============================================================
# 6. Greedy text generation
# ============================================================

@torch.inference_mode()
def generate_responses(model, tokenizer, model_name):

    model.eval()

    outputs = []

    torch.cuda.reset_peak_memory_stats(DEVICE)

    start_all = time.perf_counter()

    print("\n" + "=" * 75)
    print(f"Generating with: {model_name}")
    print("=" * 75)

    for example in PROMPTS:

        messages = [
            {
                "role": "user",
                "content": example["prompt"]
            }
        ]

        input_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(DEVICE)

        attention_mask = torch.ones_like(input_ids)

        input_tokens = input_ids.shape[-1]

        torch.cuda.synchronize(DEVICE)
        start = time.perf_counter()

        generated_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        torch.cuda.synchronize(DEVICE)

        elapsed = time.perf_counter() - start

        # Decode ONLY newly generated tokens.
        completion_ids = generated_ids[
            0,
            input_tokens:
        ]

        response = tokenizer.decode(
            completion_ids,
            skip_special_tokens=True
        ).strip()

        new_tokens = len(completion_ids)

        result = {
            "id": example["id"],
            "category": example["category"],
            "prompt": example["prompt"],
            "focus": example["focus"],
            "response": response,
            "input_tokens": int(input_tokens),
            "generated_tokens": int(new_tokens),
            "seconds": elapsed,
            "generated_tokens_per_second": (
                new_tokens / elapsed if elapsed > 0 else None
            )
        }

        outputs.append(result)

        print("\n" + "-" * 75)
        print("Prompt:", example["id"])
        print("Category:", example["category"])
        print("Input tokens:", input_tokens)
        print("Generated tokens:", new_tokens)
        print("Generation time:", round(elapsed, 3), "s")
        print("\nResponse:")
        print(response)

    torch.cuda.synchronize(DEVICE)

    total_seconds = time.perf_counter() - start_all

    peak_gib = (
        torch.cuda.max_memory_allocated(DEVICE)
        / 1024**3
    )

    return {
        "model_name": model_name,
        "total_generation_seconds": total_seconds,
        "peak_allocated_gib": peak_gib,
        "responses": outputs,
    }


# ============================================================
# 7. Additional automatic checks
# ============================================================

def evaluate_json_format(response):

    try:
        data = json.loads(response)
    except json.JSONDecodeError:
        return {
            "valid_json": False,
            "correct_structure": False
        }

    expected = {
        "name": "李华",
        "age": 24,
        "skills": ["Python", "PyTorch"],
        "employed": False,
    }

    correct = (
        isinstance(data, dict)
        and data == expected
        and type(data.get("age")) is int
        and type(data.get("employed")) is bool
    )

    return {
        "valid_json": True,
        "correct_structure": correct
    }


def evaluate_math_response(response):

    # Lightweight sanity checks, not a full semantic grader.
    return {
        "mentions_16_steps": (
            "16" in response
        ),
        "mentions_40_samples": (
            "40" in response
        )
    }


def automatic_checks(results):

    checks = {}

    for key in ("base", "sft"):

        answers = {
            item["id"]: item["response"]
            for item in results[key]["responses"]
        }

        checks[key] = {
            "json_format": evaluate_json_format(
                answers["format_03"]
            ),
            "math_sanity": evaluate_math_response(
                answers["reasoning_02"]
            ),
            "empty_responses": [
                item_id
                for item_id, response in answers.items()
                if not response
            ]
        }

    return checks


# ============================================================
# 8. Main
# ============================================================

def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    if RESULT_PATH.exists():
        raise FileExistsError(
            "Report already exists; refusing overwrite: "
            + str(RESULT_PATH)
        )

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(BEST_MODEL_PATH)

    if not TRAIN_REPORT_PATH.exists():
        raise FileNotFoundError(TRAIN_REPORT_PATH)

    program_start = time.perf_counter()

    set_seed(SEED)

    print("=" * 75)
    print("11.14 - BASE vs SFT GENERATION")
    print("=" * 75)

    print("GPU:", torch.cuda.get_device_name(DEVICE))
    print("Precision: float32")
    print("Decode: greedy")
    print("Max new tokens:", MAX_NEW_TOKENS)

    with open(
        TRAIN_REPORT_PATH,
        encoding="utf-8"
    ) as f:
        training_report = json.load(f)

    if training_report["status"] != "completed":
        raise RuntimeError(
            "Full SFT training report not completed"
        )

    best_step = training_report["best_step"]
    best_loss = training_report["best_validation_loss"]

    print("SFT Best Step:", best_step)
    print("SFT Best Validation Loss:", best_loss)

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        use_fast=True
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if tokenizer.chat_template is None:
        raise RuntimeError(
            "Tokenizer has no chat template"
        )

    # --------------------------------------------------------
    # A. Base model
    # --------------------------------------------------------

    print("\n[1] Loading base model...")

    load_start = time.perf_counter()
    base_model = load_base_model()

    base_loading_seconds = (
        time.perf_counter() - load_start
    )

    base_parameter = inspect_parameter(base_model)

    base_result = generate_responses(
        base_model,
        tokenizer,
        model_name="base"
    )

    print("\nReleasing base model GPU memory...")

    del base_model
    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # B. SFT model
    # --------------------------------------------------------

    print("\n[2] Loading SFT model...")

    load_start = time.perf_counter()

    sft_model = load_base_model()

    # We saved the raw model.state_dict(),
    # not a Hugging Face save_pretrained directory.
    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    expected_keys = set(sft_model.state_dict().keys())
    actual_keys = set(checkpoint.keys())

    if expected_keys != actual_keys:
        raise RuntimeError(
            "SFT checkpoint parameter keys mismatch. "
            f"Missing={len(expected_keys - actual_keys)}, "
            f"Unexpected={len(actual_keys - expected_keys)}"
        )

    sft_model.load_state_dict(
        checkpoint,
        strict=True
    )

    del checkpoint
    gc.collect()

    sft_model.eval()
    sft_model.config.use_cache = True

    sft_loading_seconds = (
        time.perf_counter() - load_start
    )

    sft_parameter = inspect_parameter(sft_model)

    # --------------------------------------------------------
    # C. Verify actual weight difference
    # --------------------------------------------------------

    before = base_parameter["tensor"]
    after = sft_parameter["tensor"]

    difference = (
        after.double() - before.double()
    )

    difference_l2 = (
        torch.linalg.vector_norm(difference).item()
    )

    baseline_l2 = (
        torch.linalg.vector_norm(
            before.double()
        ).item()
    )

    relative_l2 = (
        difference_l2 / max(baseline_l2, 1e-30)
    )

    max_abs_difference = (
        difference.abs().max().item()
    )

    changed_count = int(
        torch.count_nonzero(difference).item()
    )

    total_elements = difference.numel()

    weight_comparison = {
        "parameter_name": base_parameter["name"],
        "shape": base_parameter["shape"],
        "total_elements": total_elements,
        "changed_elements": changed_count,
        "relative_l2_difference": relative_l2,
        "absolute_l2_difference": difference_l2,
        "maximum_absolute_difference": max_abs_difference,
    }

    print("\n[3] Weight verification")
    print("Parameter:", base_parameter["name"])
    print("Shape:", base_parameter["shape"])
    print("Changed elements:", changed_count, "/", total_elements)
    print("Relative L2 difference:", relative_l2)
    print("Maximum absolute difference:", max_abs_difference)

    if changed_count == 0:
        raise RuntimeError(
            "Selected parameter did not change after SFT"
        )

    # --------------------------------------------------------
    # D. SFT generation
    # --------------------------------------------------------

    sft_result = generate_responses(
        sft_model,
        tokenizer,
        model_name="sft"
    )

    del sft_model
    gc.collect()
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # E. Pairwise comparison
    # --------------------------------------------------------

    base_answers = {
        item["id"]: item
        for item in base_result["responses"]
    }

    sft_answers = {
        item["id"]: item
        for item in sft_result["responses"]
    }

    comparisons = []

    print("\n" + "=" * 75)
    print("BASE vs SFT PAIRWISE COMPARISON")
    print("=" * 75)

    for example in PROMPTS:

        key = example["id"]

        base_item = base_answers[key]
        sft_item = sft_answers[key]

        comparison = {
            "id": key,
            "category": example["category"],
            "prompt": example["prompt"],
            "focus": example["focus"],
            "base_response": base_item["response"],
            "sft_response": sft_item["response"],
            "identical_output": (
                base_item["response"]
                == sft_item["response"]
            ),
            "base_tokens": base_item["generated_tokens"],
            "sft_tokens": sft_item["generated_tokens"],
            "base_seconds": base_item["seconds"],
            "sft_seconds": sft_item["seconds"],
        }

        comparisons.append(comparison)

        print("\n" + "-" * 75)
        print("Task:", key)
        print("Evaluation focus:", example["focus"])
        print("\n[BASE]")
        print(base_item["response"])
        print("\n[SFT]")
        print(sft_item["response"])

        print(
            "\nIdentical output:",
            comparison["identical_output"]
        )

    # --------------------------------------------------------
    # F. Save report
    # --------------------------------------------------------

    checks = automatic_checks({
        "base": base_result,
        "sft": sft_result
    })

    full_runtime = (
        time.perf_counter() - program_start
    )

    report = {
        "stage": "11.14",
        "base_model_path": str(MODEL_PATH),
        "best_model_path": str(BEST_MODEL_PATH),
        "sft_best_step": best_step,
        "sft_best_validation_loss": best_loss,
        "precision": "float32",
        "decode_method": "greedy",
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "prompt_count": len(PROMPTS),
        "base_loading_seconds": base_loading_seconds,
        "sft_loading_seconds": sft_loading_seconds,
        "weight_comparison": weight_comparison,
        "base": base_result,
        "sft": sft_result,
        "automatic_checks": checks,
        "comparisons": comparisons,
        "total_runtime_seconds": full_runtime,
    }

    RESULT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        RESULT_PATH,
        "x",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2
        )

    # --------------------------------------------------------
    # G. Final summary
    # --------------------------------------------------------

    different_outputs = sum(
        not item["identical_output"]
        for item in comparisons
    )

    print("\n" + "=" * 75)
    print("FINAL GENERATION SUMMARY")
    print("=" * 75)

    print("Best SFT Step:", best_step)
    print("Prompts:", len(PROMPTS))
    print("Different responses:", different_outputs)

    print("Base load time:", round(base_loading_seconds, 3), "s")
    print("SFT load time:", round(sft_loading_seconds, 3), "s")

    print(
        "Base generation time:",
        round(base_result["total_generation_seconds"], 3),
        "s"
    )

    print(
        "SFT generation time:",
        round(sft_result["total_generation_seconds"], 3),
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

    print("Automatic checks:")
    print(
        json.dumps(
            checks,
            indent=2,
            ensure_ascii=False
        )
    )

    print(
        "Total runtime:",
        round(full_runtime, 3),
        "s"
    )

    print("Report:", RESULT_PATH)
    print("Generation comparison status: SUCCESS")


if __name__ == "__main__":
    main()
