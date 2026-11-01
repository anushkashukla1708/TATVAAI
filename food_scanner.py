"""
Label reader for Tatva.

read_label(uploaded_file)  -> text, one line per table ROW (label + its numbers together)
extract_nutrients(text)    -> dict using the SAME keys the app uses:
    calories, protein, carbs, sugar, added_sugar, fat, saturated_fat,
    trans_fat, sodium, fiber, serving_size        (all PER SERVING)

Handles labels with two columns ("Per 100 g" and "Per Serve") and picks the
per-serve one. If only a per-100 g column exists, it is used as is and the
serving size is set to 100 g, so the numbers stay consistent.
"""

import re

MAX_SIDE = 1600      # photos bigger than this are shrunk: this is what stops the "stuck" spinner
MIN_WIDTH = 1000     # tiny images are enlarged to this

_reader = None       # EasyOCR model, loaded on first scan only


def _get_reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


# ------------------------------------------------------------------ OCR

def _group_rows(results):
    """Turn EasyOCR boxes into table rows: boxes on the same line are joined left to right."""
    items = []
    for box, text, conf in results:
        if conf < 0.2 or not text.strip():
            continue
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append({
            "x": min(xs),
            "yc": (min(ys) + max(ys)) / 2,
            "h": max(ys) - min(ys),
            "text": text.strip(),
        })

    if not items:
        return []

    items.sort(key=lambda i: i["yc"])
    heights = sorted(i["h"] for i in items)
    tol = 0.6 * heights[len(heights) // 2]

    rows, current = [], [items[0]]
    for it in items[1:]:
        mean_y = sum(c["yc"] for c in current) / len(current)
        if abs(it["yc"] - mean_y) <= tol:
            current.append(it)
        else:
            rows.append(current)
            current = [it]
    rows.append(current)

    return [" ".join(c["text"] for c in sorted(r, key=lambda c: c["x"])) for r in rows]


def read_label(uploaded_file):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image).convert("RGB")     # fix sideways phone photos
    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    h, w = img.shape[:2]
    longest = max(h, w)
    if longest > MAX_SIDE:
        scale = MAX_SIDE / longest
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    elif w < MIN_WIDTH:
        scale = MIN_WIDTH / w
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    results = _get_reader().readtext(gray, detail=1)
    return "\n".join(_group_rows(results))


# ------------------------------------------------------------------ parsing

_NUM = r"\d+(?:\.\d+)?"

# (app key, regex that must match the row LABEL, regex that must NOT match)
_ROWS = [
    ("added_sugar",   r"added\s*sugar",                         None),
    ("sugar",         r"sugar",                                 r"added|lactose"),
    ("saturated_fat", r"(?<!un)saturated|\bsat\.?\s*fat",       r"mono|poly|unsat"),
    ("trans_fat",     r"trans",                                 None),
    ("fat",           r"\bfat\b|total\s*fat",                   r"sat|mono|poly|trans|omega|unsat"),
    ("fiber",         r"fib(?:er|re)",                          None),
    ("protein",       r"protein",                               None),
    ("carbs",         r"carbo",                                 None),
    ("sodium",        r"sodium",                                None),
    ("calories",      r"energy|calorie",                        None),
]


def _clean_row(row):
    row = row.replace(",", ".")
    row = re.sub(rf"{_NUM}\s*%", " ", row)       # drop %RDA values
    row = re.sub(r"\([^)]*\)", " ", row)         # drop (g) (mg) (kcal)
    return row


def _split_label_numbers(row):
    m = re.search(r"\d", row)
    if not m:
        return row, []
    return row[:m.start()], [float(x) for x in re.findall(_NUM, row[m.start():])]


def extract_nutrients(text):
    lines = [l for l in (text or "").splitlines() if l.strip()]

    # ---- which column is "per serve"? (default: per-100 first, per-serve second)
    serve_first = False
    for line in lines:
        low = line.lower()
        if "100" in low and "serv" in low:
            serve_first = low.find("serv") < low.find("100")
            break

    # ---- serving size in grams
    serving = None
    for pattern in (
        rf"per\s*serv\w*\s*[:\-\(]?\s*({_NUM})\s*(?:g|ml)\b",
        rf"serving\s*size\s*[:\-]?\s*({_NUM})\s*(?:g|ml)\b",
    ):
        m = re.search(pattern, text or "", re.IGNORECASE)
        if m:
            serving = float(m.group(1))
            break

    per100, per_serve, single = {}, {}, {}

    for line in lines:
        label, nums = _split_label_numbers(_clean_row(line))
        label = label.lower()
        if not nums:
            continue
        if re.search(r"omega|mono|poly|cholesterol|vitamin|calcium|iron", label) and "fat" not in label.replace("saturated", ""):
            continue

        for key, yes, no in _ROWS:
            if re.search(yes, label) and not (no and re.search(no, label)):
                if key in per100 or key in single:
                    break                       # keep the first (top-most) match only
                if len(nums) >= 2:
                    a, b = nums[0], nums[1]
                    per100[key], per_serve[key] = (b, a) if serve_first else (a, b)
                else:
                    single[key] = nums[0]
                break

    # kJ -> kcal safety (some labels list kJ first)
    for d in (per100, per_serve, single):
        if "calories" in d and d["calories"] > 1000:
            d["calories"] = round(d["calories"] / 4.184, 1)

    keys = ["calories", "protein", "carbs", "sugar", "added_sugar", "fat",
            "saturated_fat", "trans_fat", "sodium", "fiber"]

    out = {}
    if per_serve:
        # preferred: values printed in the per-serve column
        for k in keys:
            if k in per_serve:
                out[k] = per_serve[k]
            elif k in per100 and serving:
                out[k] = round(per100[k] * serving / 100, 2)
            else:
                out[k] = None
        out["serving_size"] = serving
    else:
        # one column only: use it as printed
        for k in keys:
            out[k] = single.get(k)
        out["serving_size"] = serving if serving else 100.0   # assume per 100 g

    if out["serving_size"] is None:
        out["serving_size"] = 100.0 if not per_serve else serving

    return out