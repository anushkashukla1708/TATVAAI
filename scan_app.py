import tempfile
import streamlit as st
import easyocr
import pipeline

st.set_page_config(page_title="NutriGuide Scanner", page_icon="🥗")
st.title("🥗 NutriGuide Label Scanner")


@st.cache_resource
def get_reader():
    return easyocr.Reader(["en"], gpu=False)


goal = st.selectbox("Your goal", ["No specific goal", "Muscle gain", "Fat loss"])
img = st.file_uploader("Upload a photo of the nutrition table", type=["png", "jpg", "jpeg"])

if img:
    st.image(img, width=350)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as f:
        f.write(img.getvalue())
        path = f.name

    with st.spinner("Reading label..."):
        raw = " ".join(get_reader().readtext(path, detail=0))

    with st.expander("OCR text"):
        st.write(raw)

    n = pipeline.extract(raw)
    st.subheader("Extracted values (per 100g), edit if wrong")
    cols = st.columns(4)
    edited = {}
    for i, (k, v) in enumerate(n.items()):
        edited[k] = cols[i % 4].number_input(k, value=float(v), min_value=0.0, step=0.1)

    if st.button("Analyse"):
        res = pipeline.predict(edited)
        st.subheader("Result")
        c1, c2, c3 = st.columns(3)
        c1.metric("Nutri-Score", res["nutriscore_grade"].upper())
        c2.metric("Diabetes risk", res["diabetes_risk"].title())
        c3.metric("Goal fit", res["goal_fit"].replace("_", " ").title())

        wanted = {"Muscle gain": "muscle_gain", "Fat loss": "fat_loss"}.get(goal)
        if wanted:
            if res["goal_fit"] == wanted:
                st.success(f"Good fit for your goal: {goal.lower()}.")
            else:
                st.warning(f"Not an ideal match for {goal.lower()}.")

        st.caption("General guidance based on nutrition data, not medical advice.")