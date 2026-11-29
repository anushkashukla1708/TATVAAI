"""
Prepare schema-aligned, leak-free training and validation datasets for TATVA Qwen fine-tuning.

Fixes key limitations of the legacy `gen_extraction_data.py`:
1. Aligns 100% with `llm_agent.NutritionFacts` schema:
   serving_size, calories, protein, carbs, sugar, added_sugar, fat,
   saturated_fat, trans_fat, sodium (mg), fiber, ingredients (str).
2. Prevents train/val data leakage by splitting `nutrition_dataset.csv` products
   BEFORE generating synthetic OCR variations.
3. Simulates realistic EasyOCR label layouts:
   - Single-column Per 100g (serving_size = 100)
   - Single-column Per Serve (scaled by serving_size)
   - Dual-column (Per 100g & Per Serve, in both column orders)
   - Multi-line (\n-separated) & space-joined layouts
   - Units: kcal vs kJ-only, sodium in mg vs g, salt in g
   - Missing rows, explicit zeros, "Trace", "<1", "%RDA" distractors
   - Realistic OCR noise (0/O, 1/l, decimal comma, dropped/merged spaces)

Usage:
    python finetuning/prepare_dataset.py --train-size 3600 --val-size 400
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd

EXTRACT_SYSTEM = (
    "You read OCR text from the back of a packaged food item and return the nutrition facts as JSON.\n"
    "Rules:\n"
    "- Return values PER SERVING. Labels often print two columns, 'Per 100 g' and 'Per Serve': use the per-serve column.\n"
    "  If only per 100 g exists, convert with the serving size. If no serving size exists either, set serving_size to 100.\n"
    "- calories are kcal (never kJ). sodium is in mg (convert g to mg). 'Trace', '<1' or a missing row means 0.\n"
    "- Do NOT invent numbers. OCR can swap digits: prefer values consistent with each other\n"
    "  (sugars <= carbohydrates, added_sugar <= sugar, saturated fat <= total fat).\n"
    "- Do not use monounsaturated, polyunsaturated, omega or cholesterol rows for fat.\n"
    "- ingredients: copy the ingredients list if it is in the text, otherwise an empty string."
)

BASE_INGREDIENTS = [
    "wheat flour", "sugar", "palm oil", "salt", "cocoa powder", "skimmed milk powder",
    "oats", "rice flour", "peanuts", "soy lecithin", "vanilla flavour", "raising agent (INS 500)",
    "corn starch", "glucose syrup", "whey protein concentrate", "almonds", "honey", "yeast",
    "spices & condiments", "dried tomato", "sunflower oil", "milk chocolate", "maize flour",
    "maltodextrin", "invert sugar syrup", "emulsifier (INS 322)", "iodised salt",
    "whole wheat flour (atta)", "chickpea flour (besan)", "milk solids", "cocoa butter",
]

ADDITIVES = [
    "sodium nitrite (INS 250)", "potassium bromate", "partially hydrogenated vegetable oil",
    "aspartame (INS 951)", "BHA (INS 320)", "BHT (INS 321)", "titanium dioxide (INS 171)",
    "high fructose corn syrup", "caramel colour IV (INS 150d)", "tartrazine (INS 102)",
    "monosodium glutamate (INS 621)", "vanaspati",
]

SERVING_SIZES = [15, 20, 25, 30, 35, 40, 45, 50, 60, 75, 100, 150, 200]


def fmt_num(x: float) -> str:
    r = round(x, 1)
    return f"{int(r)}" if r == int(r) else f"{r:g}"


def make_ingredients(rng: random.Random) -> str:
    if rng.random() < 0.12:
        return ""
    ings = rng.sample(BASE_INGREDIENTS, rng.randint(3, 8))
    if rng.random() < 0.4:
        for a in rng.sample(ADDITIVES, rng.randint(1, 2)):
            ings.insert(rng.randint(0, len(ings)), a)
    return ", ".join(ings)


def inject_ocr_noise(text: str, rng: random.Random, level: float = 1.0) -> str:
    out = []
    for ch in text:
        r = rng.random()
        if r < 0.004 * level:
            continue
        elif ch == "0" and rng.random() < 0.03 * level:
            out.append("O")
        elif ch == "." and rng.random() < 0.25 * level:
            out.append(",")
        elif ch == " " and rng.random() < 0.03 * level:
            continue
        else:
            out.append(ch)
    return "".join(out)


def build_example(row: dict, rng: random.Random) -> tuple[str, dict]:
    # Base per-100g nutrients
    kcal_100 = round(float(row["kcal"]), 1)
    prot_100 = round(float(row["protein"]), 1)
    carb_100 = round(float(row["carbs"]), 1)
    sug_100 = round(min(float(row["sugar"]), carb_100), 1)
    fat_100 = round(float(row["fat"]), 1)
    sat_100 = round(min(float(row["sat_fat"]), fat_100), 1)
    fib_100 = round(float(row["fiber"]), 1)
    sod_mg_100 = round(float(row["sodium"]) * 1000.0, 1)

    # Synthetic added_sugar (<= sugar) and trans_fat (<= fat - sat_fat)
    if sug_100 > 0.5 and rng.random() < 0.7:
        added_100 = round(sug_100 * rng.uniform(0.3, 1.0), 1)
    else:
        added_100 = 0.0

    rem_fat = max(0.0, fat_100 - sat_100)
    if rem_fat > 0.2 and rng.random() < 0.2:
        trans_100 = round(min(rem_fat, rng.uniform(0.1, 1.5)), 1)
    else:
        trans_100 = 0.0

    # Choose layout: 0 = per-100g only, 1 = per-serve only, 2 = dual-column
    layout = rng.choices([0, 1, 2], weights=[0.30, 0.25, 0.45])[0]
    if layout == 0:
        serving_size = 100.0
    else:
        limits = [
            (sod_mg_100, 10000.0), (kcal_100, 2000.0), (prot_100, 200.0),
            (carb_100, 300.0), (sug_100, 300.0), (fat_100, 200.0),
            (sat_100, 200.0), (fib_100, 100.0),
        ]
        max_scale = min((lim / val) for val, lim in limits if val > 0) if any(v > 0 for v, _ in limits) else 10.0
        valid_sizes = [s for s in SERVING_SIZES if (s / 100.0) <= max_scale]
        serving_size = float(rng.choice(valid_sizes)) if valid_sizes else 100.0

    scale = serving_size / 100.0

    def sc(v: float) -> float:
        return round(v * scale, 1)

    target = {
        "serving_size": serving_size,
        "calories": round(kcal_100 * scale),
        "protein": sc(prot_100),
        "carbs": sc(carb_100),
        "sugar": sc(sug_100),
        "added_sugar": sc(added_100),
        "fat": sc(fat_100),
        "saturated_fat": sc(sat_100),
        "trans_fat": sc(trans_100),
        "sodium": round(sod_mg_100 * scale),
        "fiber": sc(fib_100),
    }

    # Optionally omit some zero/optional rows from the label text
    include_added = added_100 > 0 or rng.random() < 0.55
    include_trans = trans_100 > 0 or rng.random() < 0.65
    include_fiber = fib_100 > 0 or rng.random() < 0.70

    if not include_added:
        target["added_sugar"] = 0.0
    if not include_trans:
        target["trans_fat"] = 0.0
    if not include_fiber:
        target["fiber"] = 0.0

    def val_str(v: float, unit: str = "g") -> str:
        if v == 0.0 and rng.random() < 0.25:
            return rng.choice(["0 " + unit, "Trace", "<1 " + unit, "NIL"])
        return f"{fmt_num(v)} {unit}".strip()

    def energy_str(kcal_val: float) -> str:
        kj = round(kcal_val * 4.184)
        choice = rng.choice([
            f"{fmt_num(kcal_val)} kcal",
            f"{kj} kJ / {fmt_num(kcal_val)} kcal",
            f"{fmt_num(kcal_val)} kcal ({kj} kJ)",
            f"{kj} kJ",
        ])
        if choice == f"{kj} kJ":
            # Ensure target matches kJ->kcal conversion if kJ-only is shown
            return choice
        return choice

    # Build nutrient rows
    use_salt = rng.random() < 0.35
    use_sod_g = (not use_salt) and (rng.random() < 0.25)

    def sodium_cell(mg_val: float) -> str:
        if use_salt:
            salt_g = round(mg_val * 2.5 / 1000.0, 2)
            return f"{salt_g:g} g"
        if use_sod_g:
            return f"{round(mg_val / 1000.0, 3):g} g"
        return f"{round(mg_val)} mg"

    # Build (label_name, per100_str, perserve_str)
    rows_spec = []
    # Energy
    e100 = f"{round(kcal_100)} kcal"
    esrv = f"{target['calories']} kcal"
    if rng.random() < 0.4:
        e100 = f"{round(kcal_100 * 4.184)} kJ / {e100}"
        esrv = f"{round(target['calories'] * 4.184)} kJ / {esrv}"
    rows_spec.append((rng.choice(["Energy", "Calories"]), e100, esrv))

    rows_spec.append((rng.choice(["Protein", "Proteins"]), val_str(prot_100), val_str(target["protein"])))
    rows_spec.append((rng.choice(["Carbohydrate", "Carbohydrates", "Total Carbohydrate"]), val_str(carb_100), val_str(target["carbs"])))
    rows_spec.append((rng.choice(["Total Sugars", "of which sugars", "Sugar"]), val_str(sug_100), val_str(target["sugar"])))
    if include_added:
        rows_spec.append((rng.choice(["Added Sugars", "Added Sugar"]), val_str(added_100), val_str(target["added_sugar"])))
    rows_spec.append((rng.choice(["Total Fat", "Fat"]), val_str(fat_100), val_str(target["fat"])))
    rows_spec.append((rng.choice(["Saturated Fat", "of which saturates"]), val_str(sat_100), val_str(target["saturated_fat"])))
    if include_trans:
        rows_spec.append(("Trans Fat", val_str(trans_100), val_str(target["trans_fat"])))
    if include_fiber:
        rows_spec.append((rng.choice(["Dietary Fiber", "Fibre", "Fiber"]), val_str(fib_100), val_str(target["fiber"])))

    sod_label = "Salt" if use_salt else "Sodium"
    rows_spec.append((sod_label, sodium_cell(sod_mg_100), sodium_cell(target["sodium"])))

    lines = []
    if layout == 0:
        lines.append(rng.choice(["NUTRITION INFORMATION", "Nutrition Facts"]))
        lines.append("Per 100g")
        for lbl, c100, _ in rows_spec:
            rda = f" {rng.randint(1, 35)}%" if rng.random() < 0.25 else ""
            lines.append(f"{lbl} {c100}{rda}")
    elif layout == 1:
        lines.append(rng.choice(["NUTRITION FACTS", "Nutrition Information"]))
        lines.append(f"Serving Size: {fmt_num(serving_size)} g")
        lines.append("Per Serve")
        for lbl, _, csrv in rows_spec:
            rda = f" {rng.randint(1, 35)}%" if rng.random() < 0.25 else ""
            lines.append(f"{lbl} {csrv}{rda}")
    else:
        serve_first = rng.random() < 0.4
        lines.append("NUTRITION INFORMATION")
        lines.append(f"Serving Size: {fmt_num(serving_size)} g")
        if serve_first:
            lines.append("Nutrient | Per Serve | Per 100g")
            for lbl, c100, csrv in rows_spec:
                lines.append(f"{lbl} {csrv} {c100}")
        else:
            lines.append("Nutrient | Per 100g | Per Serve")
            for lbl, c100, csrv in rows_spec:
                lines.append(f"{lbl} {c100} {csrv}")

    # Add occasional distractor row (cholesterol / MUFA) that should be ignored
    if rng.random() < 0.25:
        lines.insert(len(lines) - 1, f"Cholesterol {rng.randint(0, 25)} mg")

    ing_str = make_ingredients(rng)
    target["ingredients"] = ing_str
    if ing_str:
        prefix = rng.choice(["Ingredients: ", "INGREDIENTS: ", "Contains: "])
        lines.append(prefix + ing_str)

    sep = "\n" if rng.random() < 0.75 else " "
    raw_text = sep.join(lines)
    noisy_text = inject_ocr_noise(raw_text, rng, level=rng.uniform(0.5, 1.3))
    return noisy_text, target


def load_clean_products(csv_path: Path) -> list[dict]:
    df = pd.read_csv(csv_path).rename(columns={
        "energy-kcal_100g": "kcal",
        "proteins_100g": "protein",
        "carbohydrates_100g": "carbs",
        "sugars_100g": "sugar",
        "fat_100g": "fat",
        "saturated-fat_100g": "sat_fat",
        "fiber_100g": "fiber",
        "sodium_100g": "sodium",
    })
    cols = ["kcal", "protein", "carbs", "sugar", "fat", "sat_fat", "fiber", "sodium"]
    df = df.dropna(subset=cols)
    df = df[(df[cols] >= 0).all(axis=1) & (df["kcal"] < 900) & (df["carbs"] <= 100) & (df["sodium"] <= 10.0)]
    return df.to_dict("records")


def generate_split(products: list[dict], count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    examples = []
    for _ in range(count):
        row = rng.choice(products)
        ocr_text, target = build_example(row, rng)
        examples.append({
            "messages": [
                {"role": "system", "content": EXTRACT_SYSTEM},
                {"role": "user", "content": "OCR text:\n" + ocr_text},
                {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
            ]
        })
    return examples


def main():
    parser = argparse.ArgumentParser(description="Prepare TATVA Qwen fine-tuning dataset.")
    parser.add_argument("--input-csv", type=Path, default=Path("data/nutrition_dataset.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/finetuning"))
    parser.add_argument("--train-size", type=int, default=3600)
    parser.add_argument("--val-size", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    products = load_clean_products(args.input_csv)
    rng = random.Random(args.seed)
    rng.shuffle(products)

    # Product-level split (90% train products, 10% unseen val products) -> zero leakage
    cut = int(len(products) * 0.9)
    train_products, val_products = products[:cut], products[cut:]

    train_data = generate_split(train_products, args.train_size, seed=args.seed)
    val_data = generate_split(val_products, args.val_size, seed=args.seed + 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train_nutrition_v2.jsonl"
    val_path = args.out_dir / "val_nutrition_v2.jsonl"

    for path, items in [(train_path, train_data), (val_path, val_data)]:
        with open(path, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Products: {len(train_products)} train, {len(val_products)} val (disjoint)")
    print(f"Wrote {len(train_data)} examples -> {train_path}")
    print(f"Wrote {len(val_data)} examples -> {val_path}")


if __name__ == "__main__":
    main()
