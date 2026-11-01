"""
Downloads REAL labelled products from Open Food Facts and saves
data/nutrition_dataset.csv in the format train_model.py expects.

Normally you do not run this file yourself: setup_tatva.py calls it.
You can still run it alone:   python download_data.py

Open Food Facts allows only about 10 search requests per minute, so this is
deliberately slow (roughly 5 minutes for ~2,500 products). It only has to
happen once; after that the CSV is reused.
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

PER_GRADE = 500          # 500 x 5 grades = about 2,500 products
COUNTRY = None           # "india" for Indian products only (far fewer graded ones)
PAGE_SIZE = 100
PAUSE = 6.5              # seconds between requests (keeps us under the free API limit)
OUT_PATH = Path("data/nutrition_dataset.csv")

API = "https://world.openfoodfacts.org/api/v2/search"
HEADERS = {"User-Agent": "Tatva-Student-Project/1.0 (educational)"}

NUTRIENT_KEYS = [
    "energy-kcal_100g", "proteins_100g", "carbohydrates_100g", "sugars_100g",
    "fat_100g", "saturated-fat_100g", "fiber_100g", "sodium_100g",
]

LIMITS = {
    "energy-kcal_100g": 900, "proteins_100g": 100, "carbohydrates_100g": 100,
    "sugars_100g": 100, "fat_100g": 100, "saturated-fat_100g": 100,
    "fiber_100g": 100, "sodium_100g": 40,
}


def fetch_page(grade, page):
    params = {
        "nutrition_grades_tags": grade,
        "page_size": PAGE_SIZE,
        "page": page,
        "sort_by": "unique_scans_n",
        "fields": "code,product_name,nutriscore_grade,nutriments",
    }
    if COUNTRY:
        params["countries_tags_en"] = COUNTRY

    for attempt in range(5):
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=60)
            if r.status_code == 200:
                return r.json().get("products", [])
            wait = 30 if r.status_code == 429 else 4 * (attempt + 1)
            print(f"   server said {r.status_code}, waiting {wait}s ...")
            time.sleep(wait)
        except requests.RequestException as e:
            print(f"   network problem ({e}), retrying ...")
            time.sleep(4 * (attempt + 1))
    return []


def clean(product, grade):
    if str(product.get("nutriscore_grade", "")).strip().lower() != grade:
        return None

    n = product.get("nutriments") or {}
    row = {"product_name": (product.get("product_name") or "").strip()[:80]}

    for key in NUTRIENT_KEYS:
        try:
            value = float(n.get(key))
        except (TypeError, ValueError):
            return None
        if value < 0 or value > LIMITS[key]:
            return None
        row[key] = value

    if row["sugars_100g"] > row["carbohydrates_100g"] + 0.5:
        return None
    if row["saturated-fat_100g"] > row["fat_100g"] + 0.5:
        return None
    if row["proteins_100g"] + row["carbohydrates_100g"] + row["fat_100g"] > 105:
        return None

    row["nutriscore_grade"] = grade
    return row


def download_dataset():
    """Download and save the CSV. Returns True on success."""
    os.makedirs(OUT_PATH.parent, exist_ok=True)

    rows, seen = [], set()
    first_request = True

    for grade in ["a", "b", "c", "d", "e"]:
        got, page = 0, 1
        print(f"Downloading grade {grade.upper()} ...")

        while got < PER_GRADE and page <= 30:
            if not first_request:
                time.sleep(PAUSE)
            first_request = False

            products = fetch_page(grade, page)
            if not products:
                break

            for p in products:
                code = p.get("code")
                if code in seen:
                    continue
                row = clean(p, grade)
                if row:
                    seen.add(code)
                    rows.append(row)
                    got += 1
                    if got >= PER_GRADE:
                        break

            print(f"   page {page}: {got}/{PER_GRADE} usable")
            page += 1

        print(f"   -> grade {grade.upper()}: {got} products")

    if not rows:
        print("\nNo data downloaded. Check your internet connection and try again.")
        return False

    df = pd.DataFrame(rows).drop_duplicates(subset=NUTRIENT_KEYS + ["nutriscore_grade"])
    df = df.sample(frac=1, random_state=1).reset_index(drop=True)
    df.to_csv(OUT_PATH, index=False)

    print(f"\nSaved {len(df)} real products to {OUT_PATH}")
    print(df["nutriscore_grade"].value_counts().sort_index().to_string())
    return True


def main():
    os.chdir(Path(__file__).resolve().parent)
    if not download_dataset():
        sys.exit(1)
    print("\nTraining the model now...\n")
    import train_model
    train_model.main()


if __name__ == "__main__":
    main()