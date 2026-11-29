import json
import sys
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "models/qwen-label-lora"
SYSTEM = ("Extract nutrition facts (per 100g) and ingredients from noisy OCR text of a "
          "food label. Reply with JSON only.")

SAMPLE = ("Nutrition Facts per 100g Energy 1850 kJ / 440 kcal Fat 18,2 g of which saturates 7.1 g "
          "Carbohydrate 60 g of which sugars 28 g Fibre 2,5 g Protein 6.4 g Salt 0.9 g "
          "Ingredients: wheat flour, sugar, palm oil, cocoa powder, salt, BHA")

arg = sys.argv[1] if len(sys.argv) > 1 else None
if arg and arg.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
    import easyocr
    text = " ".join(easyocr.Reader(["en"], gpu=False).readtext(arg, detail=0))
    print("OCR text:\n", text, "\n")
else:
    text = arg or SAMPLE

print("Loading model (first run downloads about 3 GB)...")
tok = AutoTokenizer.from_pretrained(ADAPTER)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)
model = PeftModel.from_pretrained(model, ADAPTER).eval()

msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inp = tok(prompt, return_tensors="pt")

t0 = time.time()
with torch.no_grad():
    out = model.generate(**inp, max_new_tokens=300, do_sample=False)
reply = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
print(f"Took {time.time() - t0:.0f} s\n")
print("Model output:\n", reply)

try:
    print("\nParsed OK:\n", json.dumps(json.loads(reply), indent=2))
except Exception:
    print("\nOutput was not valid JSON.")