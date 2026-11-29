import json
import random
import pandas as pd

random.seed(42)
N = 3000

SYSTEM = ("Extract nutrition facts (per 100g) and ingredients from noisy OCR text of a "
          "food label. Reply with JSON only.")

BASE = ["wheat flour", "sugar", "palm oil", "salt", "cocoa powder", "skimmed milk powder",
        "oats", "rice flour", "peanuts", "soy lecithin", "vanilla flavour", "raising agent",
        "corn starch", "glucose syrup", "whey protein", "almonds", "honey", "yeast",
        "spices", "dried tomato", "sunflower oil", "milk chocolate", "maize flour"]
ADDITIVES = ["sodium nitrite", "potassium bromate", "partially hydrogenated vegetable oil",
             "aspartame", "BHA", "BHT", "titanium dioxide", "high fructose corn syrup",
             "caramel colour IV", "tartrazine", "monosodium glutamate"]

df = pd.read_csv("data/nutrition_dataset.csv").rename(columns={
    "energy-kcal_100g": "kcal", "proteins_100g": "protein", "carbohydrates_100g": "carbs",
    "sugars_100g": "sugar", "fat_100g": "fat", "saturated-fat_100g": "sat_fat",
    "fiber_100g": "fiber", "sodium_100g": "sodium"})
F = ["kcal", "protein", "carbs", "sugar", "fat", "sat_fat", "fiber", "sodium"]
df = df.dropna(subset=F)
df = df[(df[F] >= 0).all(axis=1) & (df["kcal"] < 900) & (df["carbs"] <= 100)]
rows = df.to_dict("records")


def make_ingredients():
    ings = random.sample(BASE, random.randint(3, 8))
    if random.random() < 0.4:
        for a in random.sample(ADDITIVES, random.randint(1, 2)):
            ings.insert(random.randint(0, len(ings)), a)
    return ings


def g(x):
    return f"{round(x, 1):g}"


def build(r):
    kcal, prot, carb = round(r["kcal"]), round(r["protein"], 1), round(r["carbs"], 1)
    sug, fat = round(r["sugar"], 1), round(r["fat"], 1)
    sat, fib = round(r["sat_fat"], 1), round(r["fiber"], 1)

    if random.random() < 0.5:
        sodium_mg = round(r["sodium"] * 1000)
        salt_line = f"Sodium {sodium_mg} mg"
    else:
        salt = round(r["sodium"] * 2.5, 2)
        sodium_mg = round(salt / 2.5 * 1000)
        salt_line = f"Salt {g(salt)} g"

    kj = round(kcal * 4.184)
    energy = random.choice([f"Energy {kcal} kcal", f"Energy {kj} kJ / {kcal} kcal",
                            f"Calories {kcal} kcal"])
    lines = [
        "Nutrition Facts per 100g", energy,
        f"{random.choice(['Fat', 'Total Fat'])} {g(fat)} g",
        f"of which saturates {g(sat)} g",
        f"{random.choice(['Carbohydrate', 'Carbohydrates', 'Total Carbohydrate'])} {g(carb)} g",
        f"of which sugars {g(sug)} g",
        f"{random.choice(['Fibre', 'Fiber', 'Dietary Fiber'])} {g(fib)} g",
        f"Protein {g(prot)} g", salt_line,
    ]
    ings = make_ingredients()
    ing_text = random.choice(["Ingredients: ", "INGREDIENTS: ", "Contains: "]) + ", ".join(ings)
    text = " ".join(lines) + " " + ing_text

    target = {"calories": kcal, "protein": prot, "carbs": carb, "sugar": sug, "fat": fat,
              "saturated_fat": sat, "fiber": fib, "sodium_mg": sodium_mg,
              "ingredients": [i.lower() for i in ings]}
    return text, target


def noise(t):
    out = []
    for ch in t:
        if random.random() < 0.006:
            continue                      # dropped character
        if ch == "0" and random.random() < 0.03:
            out.append("O")               # 0 read as O
        elif ch == "." and random.random() < 0.3:
            out.append(",")               # decimal comma
        elif ch == " " and random.random() < 0.04:
            continue                      # lost space
        else:
            out.append(ch)
    return "".join(out)


examples = []
for _ in range(N):
    text, target = build(random.choice(rows))
    examples.append({"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": noise(text)},
        {"role": "assistant", "content": json.dumps(target)},
    ]})

random.shuffle(examples)
cut = int(N * 0.9)
for name, part in [("train", examples[:cut]), ("val", examples[cut:])]:
    with open(f"data/extraction_{name}.jsonl", "w", encoding="utf-8") as f:
        for e in part:
            f.write(json.dumps(e) + "\n")

print(f"Wrote data/extraction_train.jsonl ({cut}) and data/extraction_val.jsonl ({N - cut})")
print("\nSample input:\n", examples[0]["messages"][1]["content"])
print("\nSample target:\n", examples[0]["messages"][2]["content"])