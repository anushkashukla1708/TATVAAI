"""
Inference script for TATVA's fine-tuned Qwen LoRA adapter.

Supports either raw OCR text or a food label image (via food_scanner.read_label),
and validates the extracted JSON against `llm_agent.NutritionFacts`.

Usage:
    python finetuning/inference.py --adapter outputs/tatva-qwen2.5-3b-lora/final_adapter --image label.png
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm_agent import NutritionFacts  # noqa: E402
from finetuning.prepare_dataset import EXTRACT_SYSTEM  # noqa: E402

DEFAULT_SAMPLE = (
    "NUTRITION INFORMATION\n"
    "Serving Size: 30 g\n"
    "Nutrient | Per 100g | Per Serve\n"
    "Energy 440 kcal 132 kcal\n"
    "Protein 6.4 g 1.9 g\n"
    "Carbohydrate 60 g 18 g\n"
    "Total Sugars 28 g 8.4 g\n"
    "Added Sugars 20 g 6 g\n"
    "Total Fat 18.2 g 5.5 g\n"
    "Saturated Fat 7.1 g 2.1 g\n"
    "Trans Fat 0 g 0 g\n"
    "Dietary Fiber 2.5 g 0.8 g\n"
    "Sodium 360 mg 108 mg\n"
    "Ingredients: wheat flour, sugar, palm oil, cocoa powder, salt"
)


def load_model(base_model: str, adapter_path: str):
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(model, adapter_path).eval()
    return model, tokenizer


def predict(model, tokenizer, ocr_text: str) -> NutritionFacts:
    messages = [
        {"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": "OCR text:\n" + ocr_text},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=320, do_sample=False)
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return NutritionFacts.model_validate_json(reply)


def main():
    parser = argparse.ArgumentParser(description="Run TATVA Qwen LoRA inference.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--text", type=str, default=None)
    args = parser.parse_args()

    if args.image:
        from food_scanner import read_label
        ocr_text = read_label(str(args.image))
        print("=== OCR TEXT ===\n", ocr_text)
    else:
        ocr_text = args.text or DEFAULT_SAMPLE

    model, tokenizer = load_model(args.base_model, args.adapter)
    facts = predict(model, tokenizer, ocr_text)
    print("\n=== VALIDATED NUTRITION FACTS ===")
    print(json.dumps(facts.model_dump(), indent=2))


if __name__ == "__main__":
    main()
