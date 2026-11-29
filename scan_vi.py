import hashlib
import tempfile

import pandas as pd
import streamlit as st
import easyocr

import pipeline
import tatva_engine

st.set_page_config(page_title="Tatva", page_icon="🥗", layout="centered")

st.markdown("""
<style>
.block-container {max-width: 880px; padding-top: 1.5rem;}
.hero {border-radius: 18px; padding: 22px 26px; color: #fff; margin-bottom: 14px;}
.hero h2 {margin: 0 0 4px 0; font-size: 1.5rem; color: #fff;}
.hero .big {font-size: 3rem; font-weight: 800; line-height: 1;}
.hero .sub {opacity: .92; font-size: .95rem;}
.row {display:flex; justify-content:space-between; font-weight:600; margin-top:10px;}
.bar {height: 12px; border-radius: 8px; background: rgba(128,128,128,.25); overflow: hidden;}
.bar > div {height: 100%; border-radius: 8px;}
.badge {display:inline-block; padding: 3px 12px; border-radius: 20px; color:#fff;
        font-weight:700; font-size:.85rem; margin-left:8px;}
</style>
""", unsafe_allow_html=True)


def colour(score):
    return "#16a34a" if score >= 65 else "#d97706" if score >= 45 else "#dc2626"


def badge(level):
    c = {"Low": "#16a34a", "Moderate": "#d97706", "High": "#dc2626"}[level]
    return f'<span class="badge" style="background:{c}">{level}</span>'


def bar(label, score, verdict):
    c = colour(score)
    st.markdown(
        f'<div class="row"><span>{label}</span><span style="color:{c}">{score}/100 · {verdict}</span></div>'
        f'<div class="bar"><div style="width:{score}%;background:{c}"></div></div>',
        unsafe_allow_html=True)


@st.cache_resource
def get_reader():
    return easyocr.Reader(["en"], gpu=False)


@st.cache_data(show_spinner=False)
def run_ocr(data: bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as f:
        f.write(data)
    return " ".join(get_reader().readtext(f.name, detail=0))


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    basis = st.radio("Label values are", ["Per serving", "Per 100g"])
    serving_g = 30.0
    if basis == "Per 100g":
        serving_g = st.number_input("Your serving size (g)", value=30.0, min_value=1.0, step=5.0)
    st.caption("Tip: photograph the nutrition table and the ingredient list, "
               "flat, well lit, no glare.")

st.title("🥗 Tatva")
st.caption("Scan a food label. See how it fits your goals and what to watch out for.")

img = st.file_uploader("Upload a label photo", type=["png", "jpg", "jpeg"],
                       label_visibility="collapsed")
if not img:
    st.info("Upload a photo of a food label to begin.")
    st.stop()

data = img.getvalue()
fid = hashlib.md5(data).hexdigest()[:8]
with st.spinner("Reading label..."):
    raw = run_ocr(data)

t = pipeline.clean(raw)
n = pipeline.extract(raw)
added, trans = pipeline.grab(t, r"added\s*sugars?"), pipeline.grab(t, r"trans")
n["added_sugar"] = added[0] if added else 0.0
n["trans_fat"] = trans[0] if trans else 0.0

with st.expander("✏️ Check or correct the numbers read from the label"):
    cols = st.columns(5)
    vals = {}
    for i, (k, v) in enumerate(n.items()):
        vals[k] = cols[i % 5].number_input(k, value=float(v), min_value=0.0, step=0.1,
                                           key=f"{fid}_{k}")

scale = serving_g / 100 if basis == "Per 100g" else 1.0
d = {
    "calories": vals["kcal"] * scale, "protein": vals["protein"] * scale,
    "carbs": vals["carbs"] * scale, "sugar": vals["sugar"] * scale,
    "added_sugar": vals["added_sugar"] * scale, "fat": vals["fat"] * scale,
    "saturated_fat": vals["sat_fat"] * scale, "trans_fat": vals["trans_fat"] * scale,
    "sodium": vals["sodium"] * 1000 * scale, "fiber": vals["fiber"] * scale,
}
res = tatva_engine.analyze(d, raw)
sc, vd, con = res["scores"], res["verdicts"], res["concerns"]

tab1, tab2, tab3 = st.tabs(["📊 Summary", "🩺 Health screening", "🔎 Details"])

# ------------------------------------------------------------------ summary
with tab1:
    c = colour(sc["overall"])
    st.markdown(
        f'<div class="hero" style="background:linear-gradient(135deg,{c},{c}cc)">'
        f'<div class="sub">Verdict</div><h2>{res["profile"]}</h2>'
        f'<div class="big">{sc["overall"]}<span style="font-size:1.2rem">/100</span></div>'
        f'<div class="sub">Overall · {vd["overall"][0]}</div></div>',
        unsafe_allow_html=True)

    bar("💪 Muscle gain", sc["muscle_gain"], vd["muscle_gain"][0])
    bar("🔥 Fat loss", sc["fat_loss"], vd["fat_loss"][0])
    bar("⚖️ Overall", sc["overall"], vd["overall"][0])
    st.write("")

    g, w = st.columns(2)
    with g:
        with st.container(border=True):
            st.markdown("**✅ Good**")
            for x in res["good"] or ["Nothing stands out."]:
                st.write("• " + x)
    with w:
        with st.container(border=True):
            st.markdown("**⚠️ Watch out**")
            for x in res["watch"] or ["Nothing concerning."]:
                st.write("• " + x)

# ------------------------------------------------------------------ health
with tab2:
    for title, key in [("Cancer-related indicators", "cancer"),
                       ("Reproductive-health indicators", "reproductive")]:
        with st.container(border=True):
            st.markdown(f"**{title}** {badge(con[key]['level'])}", unsafe_allow_html=True)
            if con[key]["notes"]:
                for note in con[key]["notes"]:
                    st.markdown("• " + note)
            else:
                st.write("No indicators found.")

    if con["other_ingredients"]:
        with st.container(border=True):
            st.markdown("**Other ingredients to note**")
            for o in con["other_ingredients"]:
                st.markdown(f"• **{o['name']}**: {o['why']}")

    if not con["ingredient_scan_done"]:
        st.info("No ingredient text was read, so ingredient checks were skipped.")
    st.caption("These are risk indicators from public health bodies (WHO/IARC, FDA, EFSA, WCRF), "
               "not a diagnosis or proof that a food causes harm.")

# ------------------------------------------------------------------ details
with tab3:
    st.markdown("**Values used (per serving)**")
    st.dataframe(pd.DataFrame({"nutrient": list(d.keys()),
                               "value": [round(v, 2) for v in d.values()]}),
                 hide_index=True, use_container_width=True)
    with st.expander("OCR text"):
        st.write(raw)