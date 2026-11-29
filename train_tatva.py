import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

import tatva_engine as te

os.makedirs("models", exist_ok=True)

# The dataset is per 100g, but tatva_engine scores a serving. We scale to a
# 30 g serving (typical snack). Change this number if your snacks differ.
SERVING_G = 30
FEATURES = ["kcal", "protein", "carbs", "sugar", "fat", "sat_fat", "fiber", "sodium"]

# 1. Load and clean
df = pd.read_csv("data/nutrition_dataset.csv").rename(columns={
    "energy-kcal_100g": "kcal",
    "proteins_100g": "protein",
    "carbohydrates_100g": "carbs",
    "sugars_100g": "sugar",
    "fat_100g": "fat",
    "saturated-fat_100g": "sat_fat",
    "fiber_100g": "fiber",
    "sodium_100g": "sodium",   # grams per 100g
})
df = df.dropna(subset=FEATURES)
df = df[(df[FEATURES] >= 0).all(axis=1) & (df["kcal"] < 900) & (df["carbs"] <= 100)]
print(f"Clean rows: {len(df)}")


# 2. Convert each row to the dict tatva_engine expects (per serving)
def to_engine(r):
    f = SERVING_G / 100
    return {
        "calories": r.kcal * f,
        "protein": r.protein * f,
        "carbs": r.carbs * f,
        "sugar": r.sugar * f,
        "added_sugar": r.sugar * f * 0.5,   # assumption: dataset has no added sugar
        "fat": r.fat * f,
        "saturated_fat": r.sat_fat * f,
        "trans_fat": 0.0,                   # not in dataset
        "sodium": r.sodium * 1000 * f,      # engine uses mg
        "fiber": r.fiber * f,
    }


engine_inputs = [to_engine(r) for r in df.itertuples()]

# 3. Labels come from YOUR rules
df["muscle_gain"] = [te._muscle_gain_score(d) for d in engine_inputs]
df["fat_loss"] = [te._fat_loss_score(d) for d in engine_inputs]
df["overall"] = [te._overall_score(d) for d in engine_inputs]
print(df[["muscle_gain", "fat_loss", "overall"]].describe().round(1))

# 4. Train one regressor per score (0-100)
X = df[FEATURES]
for target in ["muscle_gain", "fat_loss", "overall"]:
    y = df[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = HistGradientBoostingRegressor(random_state=42).fit(X_tr, y_tr)
    pred = model.predict(X_te)
    print(f"\n{target}: MAE = {mean_absolute_error(y_te, pred):.2f} points, "
          f"R2 = {r2_score(y_te, pred):.3f}")
    joblib.dump(model, f"models/tatva_{target}.joblib")

joblib.dump({"features": FEATURES, "serving_g": SERVING_G}, "models/tatva_meta.joblib")
print("\nSaved: models/tatva_muscle_gain.joblib, tatva_fat_loss.joblib, tatva_overall.joblib")