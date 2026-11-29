"""
Evaluate Base Qwen Model vs Fine-Tuned LoRA Adapter on unseen validation data.

Computes:
- JSON validity rate (%)
- Pydantic `NutritionFacts` schema validity rate (%)
- Exact-match accuracy (all numeric fields within tolerance)
- Per-nutrient accuracy & MAE (Energy, Protein, Carbs, Total Sugars,
  Added Sugars, Total Fat, Saturated Fat, Trans Fat, Sodium, Fiber, Serving Size)
- Zero-value discrimination accuracy

Usage:
    python finetuning/evaluate.py \
        --base-model Qwen/Qwen2.5-3B-Instruct \
        --adapter outputs/tatva-qwen2.5-3b-lora/final_adapter \
        --val-file data/finetuning/val_nutrition_v2.jsonl \
        --max-samples 100
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm_agent import NutritionFacts  # noqa: E402

NUMERIC_FIELDS = [
    "serving_size",
    "calories",
    "protein",
    "carbs",
    "sugar",
    "added_sugar",
    "fat",
    "saturated_fat",
    "trans_fat",
    "sodium",
    "fiber",
]

KEY_NUTRIENTS = [
    "calories",
    "protein",
    "carbs",
    "sugar",
    "added_sugar",
    "fat",
    "saturated_fat",
    "trans_fat",
    "sodium",
]


def is_close(pred: float, true: float) -> bool:
    tol = max(0.5, 0.05 * abs(true))
    return abs(pred - true) <= tol


def extract_json_block(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return text


def evaluate_model(model, tokenizer, samples: list[dict], label: str) -> dict:
    model.eval()
    n = len(samples)
    json_valid = 0
    schema_valid = 0
    exact_match = 0

    field_correct = {k: 0 for k in NUMERIC_FIELDS}
    field_errors = {k: [] for k in NUMERIC_FIELDS}
    zero_tp = zero_total = 0

    for idx, ex in enumerate(samples):
        msgs = ex["messages"][:2]  # system + user
        truth = json.loads(ex["messages"][2]["content"])

        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=320, do_sample=False)
        raw = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        cleaned = extract_json_block(raw)

        try:
            parsed = json.loads(cleaned)
            json_valid += 1
        except Exception:
            continue

        try:
            validated = NutritionFacts.model_validate(parsed)
            schema_valid += 1
            pred = validated.model_dump()
        except Exception:
            pred = parsed if isinstance(parsed, dict) else {}

        all_ok = True
        for k in NUMERIC_FIELDS:
            t_val = float(truth.get(k, 0.0))
            try:
                p_val = float(pred.get(k, -9999.0))
            except (TypeError, ValueError):
                p_val = -9999.0

            if is_close(p_val, t_val):
                field_correct[k] += 1
            else:
                all_ok = False
            if p_val != -9999.0:
                field_errors[k].append(abs(p_val - t_val))

            if t_val == 0.0:
                zero_total += 1
                if p_val == 0.0:
                    zero_tp += 1

        if all_ok:
            exact_match += 1

        if (idx + 1) % 25 == 0:
            print(f"[{label}] Evaluated {idx + 1}/{n}...")

    per_nutrient = {}
    for k in NUMERIC_FIELDS:
        errs = field_errors[k]
        per_nutrient[k] = {
            "accuracy_pct": round(100.0 * field_correct[k] / n, 2),
            "mae": round(sum(errs) / len(errs), 3) if errs else None,
        }

    return {
        "model": label,
        "samples": n,
        "json_validity_pct": round(100.0 * json_valid / n, 2),
        "schema_validity_pct": round(100.0 * schema_valid / n, 2),
        "exact_match_pct": round(100.0 * exact_match / n, 2),
        "zero_accuracy_pct": round(100.0 * zero_tp / zero_total, 2) if zero_total else None,
        "mean_nutrient_accuracy_pct": round(
            sum(per_nutrient[k]["accuracy_pct"] for k in KEY_NUTRIENTS) / len(KEY_NUTRIENTS), 2
        ),
        "per_nutrient": per_nutrient,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Base vs Fine-Tuned Qwen on TATVA.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter", type=str, required=True)
    parser.add_argument("--val-file", type=Path, default=Path("data/finetuning/val_nutrition_v2.jsonl"))
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--out-file", type=Path, default=Path("outputs/eval_results.json"))
    args = parser.parse_args()

    with open(args.val_file, encoding="utf-8") as f:
        samples = [json.loads(line) for line in f][: args.max_samples]

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, quantization_config=bnb_config, device_map="auto"
    )

    base_res = evaluate_model(base_model, tokenizer, samples, "Base Model")
    ft_model = PeftModel.from_pretrained(base_model, args.adapter)
    ft_res = evaluate_model(ft_model, tokenizer, samples, "Fine-Tuned LoRA")

    results = {"base": base_res, "fine_tuned": ft_res}
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
