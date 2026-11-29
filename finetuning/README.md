# TATVA — Qwen2.5 Fine-Tuning Pipeline

This directory contains the reproducible QLoRA fine-tuning, evaluation, and inference pipeline for **TATVA's** food-label nutritional extraction task.

## Why This Pipeline Exists (Dataset & Schema Audit)

Inspecting the repository revealed two existing Qwen workflows:
1. **Production app (`llm_agent.py` + `app.py`)**: Uses `qwen2.5:3b` via Ollama and expects the `NutritionFacts` Pydantic schema (`serving_size`, `calories`, `protein`, `carbs`, `sugar`, `added_sugar`, `fat`, `saturated_fat`, `trans_fat`, `sodium` in mg, `fiber`, `ingredients` as a string) with **per-serving** values.
2. **Legacy training artifacts (`gen_extraction_data.py`, `models/qwen-label-lora/`, `test_qwen.py`)**: Trained `Qwen/Qwen2.5-1.5B-Instruct` on `data/extraction_train.jsonl` (2,700 rows) and `data/extraction_val.jsonl` (300 rows). However, the legacy dataset had:
   - **Schema mismatch**: Used `sodium_mg` and `ingredients: list[str]`, and lacked `serving_size`, `added_sugar`, and `trans_fat` (0/3,000 rows).
   - **Per-100g only**: No per-serving or dual-column (`Per 100g | Per Serve`) tables.
   - **Train/val leakage**: Sampled with replacement from `data/nutrition_dataset.csv` before splitting.

`finetuning/prepare_dataset.py` resolves all three issues while preserving the existing application files untouched.

## Files

| File | Purpose |
| :--- | :--- |
| `finetuning/prepare_dataset.py` | Generates leak-free, `NutritionFacts`-aligned train/val JSONL from `data/nutrition_dataset.csv` |
| `finetuning/config.yaml` | Base model, 4-bit NF4 quantization, LoRA (`r=16, alpha=32`), and SFT hyperparameters |
| `finetuning/train.py` | CLI QLoRA training script using `transformers`, `peft`, `bitsandbytes`, `trl` |
| `finetuning/evaluate.py` | Evaluates Base vs Fine-Tuned model on unseen validation examples |
| `finetuning/inference.py` | Runs inference on OCR text or label images with Pydantic validation |
| `finetuning/requirements-colab.txt` | Colab GPU dependencies |
| `finetuning/Modelfile.example` | Ollama Modelfile for serving the fine-tuned adapter in TATVA |
| `notebooks/tatva_qwen_finetuning.ipynb` | End-to-end Google Colab notebook |

## Running on Google Colab

1. Open `notebooks/tatva_qwen_finetuning.ipynb` in Google Colab.
2. Select **Runtime -> Change runtime type -> T4 GPU** (or L4 / A100).
3. Run all cells from top to bottom.

## Loading the Fine-Tuned Adapter in Python

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model = "Qwen/Qwen2.5-3B-Instruct"
adapter_path = "outputs/tatva-qwen2.5-3b-lora/final_adapter"

tokenizer = AutoTokenizer.from_pretrained(adapter_path)
model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, adapter_path).eval()
```

## Integrating with TATVA's Ollama Pipeline

1. Copy the exported `final_adapter/` directory from Colab to `outputs/tatva-qwen2.5-3b-lora/final_adapter`.
2. Register the adapter in Ollama:
   ```bash
   ollama create tatva-qwen -f finetuning/Modelfile.example
   ```
3. Point TATVA to the fine-tuned model without editing application code:
   ```bash
   set TATVA_LLM=tatva-qwen
   streamlit run app.py
   ```
