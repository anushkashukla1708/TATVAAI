"""
Tatva scoring + safety engine.

Takes the per-serving nutrient dict (calories, protein, carbs, sugar,
added_sugar, fat, saturated_fat, trans_fat, sodium, fiber, serving_size)
and optional OCR text (for the ingredient scan) and returns:

  - three 0-100 scores: muscle_gain, fat_loss, overall
  - a best-fit "profile" picked automatically (no user goal needed)
  - nutrient-level observations
  - health-concern screening (cancer-related and reproductive-health-related)

IMPORTANT: a food label cannot prove a snack is "cancerous" or harms
fertility. The screen below flags *recognised risk indicators* from public
health bodies (WHO/IARC, FDA, EFSA, WCRF). It is a prompt to look closer,
not a diagnosis.
"""

import re

import ml_bridge


# ------------------------------------------------------------------ helpers

def _num(nutrients, key):
    try:
        v = nutrients.get(key)
        return float(v) if v is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _clamp(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


def _scale(value, low, high):
    """Map value linearly: <=low -> 0, >=high -> 100."""
    if high == low:
        return 0.0
    return _clamp((value - low) / (high - low) * 100.0)


def _inverse_scale(value, good, bad):
    """Map value: <=good -> 100, >=bad -> 0."""
    return 100.0 - _scale(value, good, bad)


# ------------------------------------------------------------------ scores

def _muscle_gain_score(n):
    cal, protein = _num(n, "calories"), _num(n, "protein")
    carbs, fat = _num(n, "carbs"), _num(n, "fat")
    added, sat, trans = _num(n, "added_sugar"), _num(n, "saturated_fat"), _num(n, "trans_fat")
    fiber = _num(n, "fiber")

    # Protein density: share of calories from protein (20%+ is excellent)
    protein_pct = (protein * 4 / cal * 100) if cal > 0 else 0
    s_protein_abs = _scale(protein, 3, 20)          # 20 g / serving = full marks
    s_protein_dens = _scale(protein_pct, 8, 30)
    s_energy = 100 if 120 <= cal <= 350 else (60 if cal < 120 else _inverse_scale(cal, 350, 600))
    s_carbs = 100 if carbs >= 10 else _scale(carbs, 0, 10)  # some carbs help training
    s_quality = (
        _inverse_scale(added, 3, 15) * 0.5
        + _inverse_scale(sat, 2, 8) * 0.3
        + _inverse_scale(trans, 0, 1) * 0.2
    )
    s_fiber = _scale(fiber, 0, 5)

    score = (
        s_protein_abs * 0.35
        + s_protein_dens * 0.25
        + s_energy * 0.10
        + s_carbs * 0.05
        + s_quality * 0.20
        + s_fiber * 0.05
    )
    return round(_clamp(score))


def _fat_loss_score(n):
    cal, protein = _num(n, "calories"), _num(n, "protein")
    sugar, added = _num(n, "sugar"), _num(n, "added_sugar")
    fat, sat = _num(n, "fat"), _num(n, "saturated_fat")
    trans, fiber = _num(n, "trans_fat"), _num(n, "fiber")
    sodium = _num(n, "sodium")

    s_cal = _inverse_scale(cal, 80, 300)
    s_fiber = _scale(fiber, 0, 6)
    s_protein = _scale(protein, 0, 12)               # protein keeps you full
    s_added = _inverse_scale(added, 0, 12)
    s_sugar = _inverse_scale(sugar, 3, 20)
    s_fat = _inverse_scale(fat, 3, 15)
    s_sat = _inverse_scale(sat, 1, 6)
    s_trans = _inverse_scale(trans, 0, 0.5)

    score = (
        s_cal * 0.28
        + s_fiber * 0.15
        + s_protein * 0.15
        + s_added * 0.15
        + s_sugar * 0.07
        + s_fat * 0.08
        + s_sat * 0.07
        + s_trans * 0.05
    )
    return round(_clamp(score))


def _overall_score(n):
    cal, protein = _num(n, "calories"), _num(n, "protein")
    sugar, added = _num(n, "sugar"), _num(n, "added_sugar")
    sat, trans = _num(n, "saturated_fat"), _num(n, "trans_fat")
    fiber, sodium = _num(n, "fiber"), _num(n, "sodium")

    positives = (
        _scale(fiber, 0, 5) * 0.55
        + _scale(protein, 0, 12) * 0.45
    )
    negatives_ok = (
        _inverse_scale(added, 0, 12) * 0.32
        + _inverse_scale(sat, 1, 6) * 0.22
        + _inverse_scale(sodium, 120, 600) * 0.22
        + _inverse_scale(trans, 0, 0.5) * 0.14
        + _inverse_scale(cal, 120, 400) * 0.10
    )
    score = positives * 0.30 + negatives_ok * 0.70
    return round(_clamp(score))


def _verdict(score):
    if score >= 80:
        return "Excellent fit", "good"
    if score >= 65:
        return "Good fit", "good"
    if score >= 45:
        return "Moderate fit", "warn"
    if score >= 25:
        return "Poor fit", "bad"
    return "Very poor fit", "bad"


# ------------------------------------------------------------------ ingredient scan

# (regex, label, concern text, source)
CANCER_INGREDIENT_FLAGS = [
    (r"sodium nitrite|sodium nitrate|potassium nitrite|potassium nitrate|\bnitrite|\bnitrate|\bins ?250\b|\bins ?251\b|\be250\b|\be251\b",
     "Nitrites / nitrates (cured meat)",
     "Processed meat preserved with nitrites is classified by IARC/WHO as carcinogenic to humans (Group 1; link with colorectal cancer).",
     "IARC Group 1 (processed meat)"),
    (r"potassium bromate|\bbromate\b|\bins ?924\b|\be924\b",
     "Potassium bromate",
     "Dough improver classified as possibly carcinogenic (IARC 2B). Banned in the EU, UK, Canada and India.",
     "IARC 2B"),
    (r"\bbha\b|butylated hydroxyanisole|\bins ?320\b|\be320\b",
     "BHA (butylated hydroxyanisole)",
     "Antioxidant preservative classified as possibly carcinogenic (IARC 2B).",
     "IARC 2B"),
    (r"aspartame|\bins ?951\b|\be951\b",
     "Aspartame",
     "Sweetener classified by IARC in 2023 as possibly carcinogenic (2B). JECFA kept the acceptable daily intake unchanged, so moderate intake is considered within limits.",
     "IARC 2B (2023)"),
    (r"titanium dioxide|\bins ?171\b|\be171\b",
     "Titanium dioxide (E171)",
     "Whitening colour no longer considered safe as a food additive by EFSA (2021) because genotoxicity could not be ruled out. Banned in the EU.",
     "EFSA 2021"),
    (r"caramel colou?r\W*(iv|4|class iv)|\bins ?150d\b|\be150d\b",
     "Caramel colour IV (4-MEI)",
     "Can contain 4-methylimidazole, a possible carcinogen (IARC 2B).",
     "IARC 2B"),
    (r"brominated vegetable oil|\bbvo\b",
     "Brominated vegetable oil",
     "Removed from food in the US because of health concerns.",
     "FDA 2024"),
    (r"red 3|erythrosine|\bins ?127\b|\be127\b",
     "Erythrosine (Red No. 3)",
     "Banned in US foods by FDA (2025) after animal studies linked it to cancer.",
     "FDA"),
]

REPRO_INGREDIENT_FLAGS = [
    (r"partially hydrogenated|hydrogenated (vegetable )?(oil|fat)|vanaspati|margarine",
     "Hydrogenated fats (source of trans fat)",
     "Higher trans-fat intake is associated with ovulatory infertility in women and lower semen quality in men.",
     "Observational studies (Harvard Nurses' Health Study II; semen-quality studies)"),
    (r"\bbpa\b|bisphenol|phthalate",
     "BPA / phthalate mention",
     "Endocrine-disrupting chemicals linked to hormonal and fertility effects.",
     "Endocrine Society"),
    (r"\bbht\b|butylated hydroxytoluene|\bins ?321\b|\be321\b",
     "BHT (butylated hydroxytoluene)",
     "Preservative with limited evidence of endocrine effects in animal studies; human evidence is weak.",
     "Animal studies"),
    (r"monosodium glutamate|\bmsg\b|\bins ?621\b|\be621\b",
     None,  # intentionally not flagged: no solid evidence; kept so we document the decision
     None, None),
]

OTHER_INGREDIENT_FLAGS = [
    (r"high[- ]fructose corn syrup|\bhfcs\b|glucose[- ]fructose syrup",
     "High-fructose corn syrup",
     "Concentrated sugar source; counts towards added sugar."),
    (r"palm (oil|olein)",
     "Palm oil",
     "High in saturated fat; check saturated fat value."),
    (r"artificial (colou?r|flavou?r)|tartrazine|sunset yellow|allura red|\bins ?102\b|\bins ?110\b|\bins ?129\b",
     "Synthetic colours / flavours",
     "Some synthetic food dyes are linked to hyperactivity in sensitive children (EFSA labelling requirement in EU)."),
]


def scan_ingredients(ocr_text):
    """Scan OCR text for known ingredient red flags."""
    text = (ocr_text or "").lower()
    cancer, repro, other = [], [], []
    if not text.strip():
        return cancer, repro, other

    for pattern, label, why, source in CANCER_INGREDIENT_FLAGS:
        if re.search(pattern, text):
            cancer.append({"name": label, "why": why, "source": source})

    for pattern, label, why, source in REPRO_INGREDIENT_FLAGS:
        if label and re.search(pattern, text):
            repro.append({"name": label, "why": why, "source": source})

    for pattern, label, why in OTHER_INGREDIENT_FLAGS:
        if re.search(pattern, text):
            other.append({"name": label, "why": why})

    return cancer, repro, other


# ------------------------------------------------------------------ health concern screen

def _risk_level(points):
    if points >= 3:
        return "High"
    if points >= 1:
        return "Moderate"
    return "Low"


def screen_health_concerns(n, ocr_text=""):
    sugar, added = _num(n, "sugar"), _num(n, "added_sugar")
    sat, trans = _num(n, "saturated_fat"), _num(n, "trans_fat")
    sodium, fiber = _num(n, "sodium"), _num(n, "fiber")
    fat, cal = _num(n, "fat"), _num(n, "calories")

    cancer_ing, repro_ing, other_ing = scan_ingredients(ocr_text)

    # ---------------- cancer-related indicators
    cancer_pts = 0
    cancer_notes = []

    for item in cancer_ing:
        cancer_pts += 2
        cancer_notes.append(f"**{item['name']}** found in ingredients. {item['why']} ({item['source']})")

    if added >= 15:
        cancer_pts += 1
        cancer_notes.append(
            f"High added sugar ({added:g} g). Frequent high-sugar intake promotes weight gain, "
            "and excess body fat is an established risk factor for several cancers (WCRF)."
        )
    if trans >= 0.5:
        cancer_pts += 1
        cancer_notes.append(
            f"Trans fat present ({trans:g} g). Linked mainly to heart disease; no WHO recommendation "
            "to exceed 1% of energy."
        )
    if sodium >= 600:
        cancer_pts += 1
        cancer_notes.append(
            f"High sodium ({sodium:g} mg). High-salt and salt-preserved foods are linked to stomach cancer risk (WCRF)."
        )
    if fiber >= 3:
        cancer_notes.append(
            f"Good fibre ({fiber:g} g). Higher fibre intake is associated with lower colorectal cancer risk (WCRF)."
        )

    # ---------------- reproductive-health indicators
    repro_pts = 0
    repro_notes = []

    for item in repro_ing:
        repro_pts += 2
        repro_notes.append(f"**{item['name']}** found in ingredients. {item['why']} ({item['source']})")

    if trans >= 0.5:
        repro_pts += 2
        repro_notes.append(
            f"Trans fat present ({trans:g} g). Diets high in trans fat are associated with ovulatory "
            "infertility and reduced sperm quality in observational studies."
        )
    if added >= 15 or sugar >= 25:
        repro_pts += 1
        repro_notes.append(
            "High sugar load. Frequent high-sugar intake is associated with insulin resistance, "
            "which affects PCOS and ovulation, and with lower semen quality."
        )
    if sat >= 6:
        repro_pts += 1
        repro_notes.append(
            f"High saturated fat ({sat:g} g). Diets high in saturated fat are associated with lower sperm concentration."
        )

    cancer_level = _risk_level(cancer_pts)
    repro_level = _risk_level(repro_pts)

    have_text = bool((ocr_text or "").strip())

    return {
        "cancer": {
            "level": cancer_level,
            "notes": cancer_notes,
            "flagged": cancer_ing,
        },
        "reproductive": {
            "level": repro_level,
            "notes": repro_notes,
            "flagged": repro_ing,
        },
        "other_ingredients": other_ing,
        "ingredient_scan_done": have_text,
    }


# ------------------------------------------------------------------ notes per nutrient

def _observations(n):
    protein, fiber = _num(n, "protein"), _num(n, "fiber")
    added, sodium = _num(n, "added_sugar"), _num(n, "sodium")
    sat, trans = _num(n, "saturated_fat"), _num(n, "trans_fat")
    cal = _num(n, "calories")

    good, watch = [], []

    if protein >= 10:
        good.append(f"Protein-rich: {protein:g} g per serving.")
    elif protein >= 5:
        good.append(f"Moderate protein: {protein:g} g per serving.")
    else:
        watch.append(f"Low protein ({protein:g} g). Not much help for muscle repair.")

    if fiber >= 4:
        good.append(f"High fibre: {fiber:g} g per serving.")
    elif fiber < 1.5:
        watch.append(f"Very little fibre ({fiber:g} g).")

    if added <= 2:
        good.append("Little to no added sugar.")
    elif added >= 12:
        watch.append(f"High added sugar: {added:g} g. WHO suggests staying under about 25 g a day.")
    elif added >= 6:
        watch.append(f"Added sugar is noticeable ({added:g} g).")

    if sodium >= 400:
        watch.append(f"High sodium: {sodium:g} mg in one serving.")
    elif sodium <= 140 and sodium > 0:
        good.append(f"Low sodium ({sodium:g} mg).")

    if trans >= 0.5:
        watch.append(f"Contains trans fat ({trans:g} g). Best avoided.")
    if sat >= 5:
        watch.append(f"High saturated fat: {sat:g} g.")
    if cal >= 350:
        watch.append(f"Energy dense: {cal:g} kcal per serving.")

    return good, watch


# ------------------------------------------------------------------ main entry

def analyze(nutrients, ocr_text=""):
    mg = _muscle_gain_score(nutrients)
    fl = _fat_loss_score(nutrients)
    rule_overall = _overall_score(nutrients)
    ov = rule_overall

    # ML Nutri-Score model: blended 50/50 into the overall score when available
    ml = ml_bridge.predict(nutrients)
    if ml.get("available"):
        ov = round(0.5 * rule_overall + 0.5 * ml["score"])

    scores = {
        "muscle_gain": mg,
        "fat_loss": fl,
        "overall": ov,
    }

    best_key = max(scores, key=scores.get)
    profile_names = {
        "muscle_gain": "Muscle-building snack",
        "fat_loss": "Weight-management snack",
        "overall": "All-round balanced snack",
    }

    # If everything is weak, say so instead of crowning a "winner"
    if scores[best_key] < 55:
        profile = "Occasional treat"
    else:
        profile = profile_names[best_key]

    good, watch = _observations(nutrients)
    concerns = screen_health_concerns(nutrients, ocr_text)

    return {
        "scores": scores,
        "verdicts": {k: _verdict(v) for k, v in scores.items()},
        "best": best_key,
        "profile": profile,
        "good": good,
        "watch": watch,
        "concerns": concerns,
        "ml": ml,
        "rule_overall": rule_overall,
    }