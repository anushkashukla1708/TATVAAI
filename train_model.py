import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report

os.makedirs("models", exist_ok=True)

# 1. Load and clean
df = pd.read_csv("data/nutrition_dataset.csv")
df = df.rename(columns={
    "energy-kcal_100g": "kcal",
    "proteins_100g": "protein",
    "carbohydrates_100g": "carbs",
    "sugars_100g": "sugar",
    "fat_100g": "fat",
    "saturated-fat_100g": "sat_fat",
    "fiber_100g": "fiber",
    "sodium_100g": "sodium",
})
FEATURES = ["kcal", "protein", "carbs", "sugar", "fat", "sat_fat", "fiber", "sodium"]

df = df.dropna(subset=["nutriscore_grade"] + FEATURES)
df["nutriscore_grade"] = df["nutriscore_grade"].str.lower().str.strip()
df = df[df["nutriscore_grade"].isin(list("abcde"))]
df = df[(df[FEATURES] >= 0).all(axis=1) & (df["kcal"] < 900) & (df["carbs"] <= 100)]
print(f"Clean rows: {len(df)}")


# 2. Labels generated from rules (replace with your tatva_engine rules later)
def diabetes_risk(r):
    score = 0
    score += 2 if r.sugar > 15 else 1 if r.sugar > 5 else 0
    score += 2 if r.carbs > 60 else 1 if r.carbs > 40 else 0
    score += 1 if r.sat_fat > 5 else 0
    score -= 1 if r.fiber > 5 else 0
    return "high" if score >= 4 else "medium" if score >= 2 else "low"


def goal_fit(r):
    if r.protein >= 12 and r.sugar < 10:
        return "muscle_gain"
    if r.kcal < 200 and r.fiber >= 3 and r.sugar < 8:
        return "fat_loss"
    return "neutral"


df["diabetes_risk"] = df.apply(diabetes_risk, axis=1)
df["goal_fit"] = df.apply(goal_fit, axis=1)


# 3. Train one model per target
def train(target):
    X, y = df[FEATURES], df[target]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = HistGradientBoostingClassifier(random_state=42).fit(X_tr, y_tr)
    print(f"\n=== {target} ===")
    print(classification_report(y_te, model.predict(X_te)))
    joblib.dump(model, f"models/{target}.joblib")


for t in ["nutriscore_grade", "diabetes_risk", "goal_fit"]:
    train(t)

joblib.dump(FEATURES, "models/features.joblib")
print("\nSaved models to models/")

# 4. Quick test on one food (per 100g)
sample = pd.DataFrame([{
    "kcal": 520, "protein": 6, "carbs": 62, "sugar": 38,
    "fat": 27, "sat_fat": 10, "fiber": 3, "sodium": 0.1,
}])[FEATURES]
for t in ["nutriscore_grade", "diabetes_risk", "goal_fit"]:
    m = joblib.load(f"models/{t}.joblib")
    print(t, "->", m.predict(sample)[0])