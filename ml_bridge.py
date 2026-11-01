"""
Bridge between the Tatva app and the trained Nutri-Score model.

The model (train_model.py -> models/food_classifier.pkl) was trained on
PER-100 g values, but the app collects PER-SERVING values. This module
converts between the two using the serving size, then predicts the grade.

It never raises: if anything is wrong it returns {"available": False, ...}
with a reason, so the app falls back to the rule-based scores.
"""

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

# Resolved relative to this file, so it works no matter where streamlit is launched from
MODEL_PATH = Path(__file__).resolve().parent / "models" / "food_classifier.pkl"

# Turns the grade probabilities into a single 0-100 number
GRADE_POINTS = {"a": 100, "b": 80, "c": 60, "d": 40, "e": 20}


@lru_cache(maxsize=2)
def _load(path_str):
    """Load the pickle once and keep it in memory."""
    return joblib.load(path_str)


def _get(n, key):
    try:
        v = n.get(key)
        return float(v) if v is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def to_per_100g(nutrients):
    """Convert per-serving nutrients to the model's per-100 g feature names.

    Returns None if the serving size is missing or zero.
    """
    serving = _get(nutrients, "serving_size")
    if serving <= 0:
        return None

    k = 100.0 / serving
    return {
        "energy-kcal_100g": _get(nutrients, "calories") * k,
        "proteins_100g": _get(nutrients, "protein") * k,
        "carbohydrates_100g": _get(nutrients, "carbs") * k,
        "sugars_100g": _get(nutrients, "sugar") * k,
        "fat_100g": _get(nutrients, "fat") * k,
        "saturated-fat_100g": _get(nutrients, "saturated_fat") * k,
        "fiber_100g": _get(nutrients, "fiber") * k,
        # model expects milligrams per 100 g; the app's sodium is already mg per serving
        "sodium_mg_100g": _get(nutrients, "sodium") * k,
    }


def predict(nutrients, model_path=MODEL_PATH):
    """Predict the Nutri-Score grade for per-serving nutrients."""
    try:
        per100 = to_per_100g(nutrients)
        if per100 is None:
            return {
                "available": False,
                "reason": "Serving size is 0, so values cannot be converted to per 100 g. "
                          "Enter the serving size (g) to enable the ML grade.",
            }

        saved = _load(str(model_path))
        model, features = saved["model"], saved["features"]

        missing = [f for f in features if f not in per100]
        if missing:
            return {"available": False, "reason": f"Model needs features the app does not provide: {missing}"}

        X = pd.DataFrame([[per100[f] for f in features]], columns=features)

        grade = str(model.predict(X)[0]).lower()

        probs = {}
        if hasattr(model, "predict_proba"):
            for g, p in zip(model.classes_, model.predict_proba(X)[0]):
                probs[str(g).lower()] = round(float(p) * 100, 1)

        # Expected 0-100 score across grades; falls back to the single predicted grade
        if probs and sum(probs.values()) > 0:
            total = sum(probs.values())
            score = sum(GRADE_POINTS.get(g, 50) * p for g, p in probs.items()) / total
        else:
            score = GRADE_POINTS.get(grade, 50)

        return {
            "available": True,
            "grade": grade.upper(),
            "probabilities": dict(sorted(probs.items())),
            "confidence": max(probs.values()) if probs else None,
            "score": round(score),
            "per100": per100,
        }

    except FileNotFoundError:
        return {"available": False, "reason": "Model file not found. Run `python train_model.py` first."}
    except Exception as e:  # keep the app alive no matter what
        return {"available": False, "reason": f"ML model error: {e}"}