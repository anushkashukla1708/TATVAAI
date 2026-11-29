import tempfile
import streamlit as st
import easyocr

import pipeline
import tatva_engine

st.set_page_config(page_title="Tatva Scanner", page_icon="🥗")
st.title("🥗 Tatva Label Scanner")


@st.cache_resource
def get_reader():
    return easyocr.Reader(["en"], gpu=False)


basis = st.radio("Label values are", ["Per serving", "Per 100g"], horizontal=True)
serving_g = 30.0
if basis == "Per 100g":
    serving_g = st.number_input("Your serving size (g)", value=30.0, min_value=1.0, step=5.0)

img = st.file_uploader("Upload a photo of the label", type=["png", "jpg", "jpeg"])

if img:
    st.image(img, width=350)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as f:
        f.write(img.getvalue())
        path = f.name

    with st.spinner("Reading label..."):
        raw = " ".join(get_reader().readtext(path, detail=0))

    with st.expander("OCR text (ingredients are scanned from this)"):
        st.write(raw)

    t = pipeline.clean(raw)
    n = pipeline.extract(raw)
    added = pipeline.grab(t, r"added\s*sugars?")
    trans = pipeline.grab(t, r"trans")
    n["added_sugar"] = added[0] if added else 0.0
    n["trans_fat"] = trans[0] if trans else 0.0

    st.subheader("Extracted values (edit if wrong)")
    cols = st.columns(5)
    vals = {}
    for i, (k, v) in enumerate(n.items()):
        vals[k] = cols[i % 5].number_input(k, value=float(v), min_value=0.0, step=0.1)

    if st.button("Analyse"):
        scale = serving_g / 100 if basis == "Per 100g" else 1.0
        d = {
            "calories": vals["kcal"] * scale,
            "protein": vals["protein"] * scale,
            "carbs": vals["carbs"] * scale,
            "sugar": vals["sugar"] * scale,
            "added_sugar": vals["added_sugar"] * scale,
            "fat": vals["fat"] * scale,
            "saturated_fat": vals["sat_fat"] * scale,
            "trans_fat": vals["trans_fat"] * scale,
            "sodium": vals["sodium"] * 1000 * scale,  # g -> mg
            "fiber": vals["fiber"] * scale,
        }
        res = tatva_engine.analyze(d, raw)

        st.subheader(res["profile"])
        c1, c2, c3 = st.columns(3)
        for col, key, title in [(c1, "muscle_gain", "Muscle gain"),
                                (c2, "fat_loss", "Fat loss"),
                                (c3, "overall", "Overall")]:
            col.metric(title, f"{res['scores'][key]}/100", res["verdicts"][key][0])

        if res["good"]:
            st.markdown("**Good**")
            for g in res["good"]:
                st.write("✅ " + g)
        if res["watch"]:
            st.markdown("**Watch out**")
            for w in res["watch"]:
                st.write("⚠️ " + w)

        st.subheader("Health screening")
        con = res["concerns"]
        st.write(f"**Cancer-related indicators:** {con['cancer']['level']}")
        for note in con["cancer"]["notes"]:
            st.write("• " + note)
        st.write(f"**Reproductive-health indicators:** {con['reproductive']['level']}")
        for note in con["reproductive"]["notes"]:
            st.write("• " + note)
        for o in con["other_ingredients"]:
            st.write(f"• **{o['name']}**: {o['why']}")
        if not con["ingredient_scan_done"]:
            st.info("No ingredient text found, so ingredient checks were skipped.")

        st.caption("These are risk indicators from public health bodies, not a diagnosis "
                   "or proof that a food harms health.")