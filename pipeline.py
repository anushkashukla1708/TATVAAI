import re
import sys
import joblib
import pandas as pd
import easyocr


def read_label(path):
    reader = easyocr.Reader(["en"], gpu=False)
    return " ".join(reader.readtext(path, detail=0))


def clean(text):
    t = text.lower().replace(",", ".")
    t = re.sub(r"(?<=\d)o(?=\d|\s|g)", "0", t)  # OCR reads 0 as o
    return t


def grab(text, name_regex):
    """Find number (and unit) after a nutrient name. Returns (value, unit) or None."""
    m = re.search(r"(?:" + name_regex + r")[^\d]{0,25}(\d+\.?\d*)\s*(mg|g|kcal|kj)?", text)
    if not m or m.group(1) is None:
        return None
    return float(m.group(1)), (m.group(2) or "")


def extract(raw_text):
    t = clean(raw_text)
    out = {}

    # energy: prefer the number right before "kcal"
    m = re.search(r"(\d+\.?\d*)\s*kcal", t)
    if m:
        out["kcal"] = float(m.group(1))
    else:
        e = grab(t, r"(?:energy|calories)")
        out["kcal"] = e[0] if e else 0.0

    # saturated fat first, then remove it so "fat" does not match it
    sf = grab(t, r"saturated\s*(?:fat|fatty acids)|sat\.?\s*fat")
    out["sat_fat"] = sf[0] if sf else 0.0
    t_nosat = re.sub(
        r"saturated\s*(?:fat|fatty acids)[^\d]{0,25}\d+\.?\d*\s*g?|sat\.?\s*fat[^\d]{0,25}\d+\.?\d*\s*g?",
        " ", t)

    for key, pat, src in [
        ("protein", r"protein", t),
        ("carbs", r"carbohydrates?|carbs", t),
        ("sugar", r"sugars?", t),
        ("fat", r"(?:total\s+)?fat", t_nosat),
        ("fiber", r"fib(?:re|er)|dietary fib(?:re|er)", t),
    ]:
        r = grab(src, pat)
        out[key] = r[0] if r else 0.0

    # sodium in g per 100g (labels often give mg, or only salt)
    s = grab(t, r"sodium")
    if s:
        out["sodium"] = s[0] / 1000 if (s[1] == "mg" or s[0] > 5) else s[0]
    else:
        salt = grab(t, r"salt")
        out["sodium"] = (salt[0] / 2.5) if salt else 0.0
    return out


def predict(nutrients):
    features = joblib.load("models/features.joblib")
    X = pd.DataFrame([nutrients])[features]
    result = {}
    for target in ["nutriscore_grade", "diabetes_risk", "goal_fit"]:
        model = joblib.load(f"models/{target}.joblib")
        result[target] = model.predict(X)[0]
    return result


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "label.png"
    raw = read_label(path)
    print("\n--- OCR TEXT ---\n", raw)

    nutrients = extract(raw)
    print("\n--- EXTRACTED (per 100g) ---")
    for k, v in nutrients.items():
        print(f"{k:10s} {v}")
    missing = [k for k, v in nutrients.items() if v == 0.0]
    if missing:
        print("\nNot found (check OCR text):", missing)

    res = predict(nutrients)
    print("\n--- RESULT ---")
    print("Nutri-Score :", res["nutriscore_grade"].upper())
    print("Diabetes risk:", res["diabetes_risk"])
    print("Goal fit     :", res["goal_fit"])
    print("\nGeneral guidance only, not medical advice.")