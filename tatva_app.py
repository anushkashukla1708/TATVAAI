import hashlib
import html
import tempfile

import easyocr
import streamlit as st

import pipeline
from tatva_engine import analyze

st.set_page_config(page_title="Tatva", page_icon="🥗", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root { --bg:#FFFBF6; --line:#F1E6D8; --ink:#3B2A4A; --muted:#7C6C8A; --coral:#FF6B5B; --orange:#FF9A3D;
        --peach:#FFEDE0; --leaf:#2FAE66; --lav:#8B7CF6; --lav-soft:#EFECFF; }
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], .main {
    background: var(--bg) !important; color: var(--ink); font-family:'Plus Jakarta Sans',sans-serif; }
.stApp { background: radial-gradient(800px 380px at 100% -5%, #FFE6D6 0%, rgba(255,230,214,0) 65%),
         radial-gradient(700px 380px at -5% 8%, #EEEAFF 0%, rgba(238,234,255,0) 65%), var(--bg) !important; }
[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer { display:none !important; }
.block-container { max-width: 1160px; padding-top: 1.2rem; padding-bottom: 2rem; }
h1,h2,h3,h4 { color: var(--ink); font-family:'Baloo 2',cursive; }
p, li, label, span { color: var(--ink); }
@keyframes rise { from {opacity:0; transform:translateY(10px);} to {opacity:1; transform:none;} }
@keyframes bob { 0%,100% {transform:translateY(0) rotate(-3deg);} 50% {transform:translateY(-10px) rotate(3deg);} }

.topbar { display:flex; align-items:center; justify-content:space-between; }
.brand { display:flex; align-items:center; gap:12px; font-family:'Baloo 2',cursive; font-size:34px; font-weight:800; }
.brand .logo { width:48px; height:48px; border-radius:15px; font-size:27px; background:linear-gradient(135deg,#FFD36E,var(--coral));
    display:flex; align-items:center; justify-content:center; box-shadow:0 8px 18px rgba(255,107,91,.3); transform:rotate(-6deg); }
.brand small { font-family:'Plus Jakarta Sans',sans-serif; font-size:11.5px; font-weight:800; letter-spacing:2px; color:var(--coral); text-transform:uppercase; }
.hero { background:linear-gradient(135deg,#FFFFFF 0%,#FFF0E4 100%); border:1px solid var(--line); border-radius:32px; padding:34px 44px;
    margin:16px 0; display:flex; align-items:center; gap:20px; box-shadow:0 22px 50px rgba(255,107,91,.12); animation:rise .6s ease both; }
.hero-left { flex:1.4; } .hero-right { flex:1; text-align:center; }
.hero-badge { display:inline-block; background:var(--lav-soft); color:#5B4BD5; border-radius:999px; padding:6px 14px; font-weight:800; font-size:12px; letter-spacing:.8px; }
.hero h1 { font-size:50px; font-weight:800; line-height:1.05; margin:14px 0 10px 0; }
.hero h1 .grad { background:linear-gradient(90deg,var(--coral),var(--orange)); -webkit-background-clip:text; background-clip:text; color:transparent; -webkit-text-fill-color:transparent; }
.hero p { font-size:16px; line-height:1.7; color:#5E4E6E; max-width:560px; font-weight:500; }
.tag { display:inline-block; background:#fff; border:1px solid var(--line); border-radius:999px; padding:6px 13px; font-size:13px; font-weight:700; margin:0 6px 6px 0; }
.mascot { font-size:120px; animation:bob 3.6s ease-in-out infinite; }

.section-title { font-family:'Baloo 2',cursive; font-size:30px; font-weight:800; margin:6px 0 2px 0; }
.section-subtitle { color:var(--muted); font-size:15px; margin-bottom:16px; font-weight:600; }
.small-label { color:var(--muted); font-size:11.5px; font-weight:800; letter-spacing:1.5px; text-transform:uppercase; }

.stTabs [data-baseweb="tab-list"] { gap:6px; background:#fff; padding:6px; border-radius:18px; border:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { height:48px; border-radius:13px; padding:0 22px; background:transparent; color:var(--muted); font-weight:800; }
.stTabs [aria-selected="true"] { background:linear-gradient(120deg,var(--coral),var(--orange)) !important; box-shadow:0 8px 18px rgba(255,107,91,.32); }
.stTabs [aria-selected="true"] p { color:#fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none !important; }
.stButton > button, .stFormSubmitButton > button { background:linear-gradient(120deg,#25B58F,#3FD0A5); color:#fff; border:none; border-radius:14px;
    min-height:50px; font-size:16px; font-weight:800; font-family:'Baloo 2',cursive; box-shadow:0 10px 22px rgba(43,191,155,.35); }
.stButton > button p, .stFormSubmitButton > button p { color:#fff !important; }
[data-testid="stFileUploader"] { background:#fff; border:2px dashed #FFB88A; border-radius:22px; padding:14px; }
[data-testid="stFileUploader"] section { background:var(--bg) !important; }
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="base-input"] { background:#fff !important; border-color:var(--line) !important; border-radius:12px !important; }
[data-testid="stNumberInput"] input, textarea { background:#fff !important; color:var(--ink) !important; }
[data-testid="stForm"] { background:#fff; border:1px solid var(--line); border-radius:22px; padding:22px; }
[data-testid="stExpander"] { background:#fff; border:1px solid var(--line); border-radius:16px; }

.card { background:#fff; border:1px solid var(--line); border-radius:22px; padding:22px; margin:8px 0; box-shadow:0 10px 26px rgba(59,42,74,.06); animation:rise .5s ease both; }
.card.soft { background:var(--peach); box-shadow:none; border-color:#FFD9BF; }
.profile { background:linear-gradient(120deg,#FFF4D6,#FFE6EF); border:1px solid #FFE0A3; border-radius:24px; padding:22px 28px; margin:10px 0 18px 0; }
.profile h2 { margin:4px 0; font-size:32px; } .profile p { color:#6A4E5E; margin:0; font-weight:600; }

.ring-wrap { text-align:center; }
.ring { width:150px; height:150px; border-radius:50%; margin:6px auto 10px auto; display:flex; align-items:center; justify-content:center; }
.ring-inner { width:114px; height:114px; border-radius:50%; background:#fff; display:flex; align-items:center; justify-content:center; }
.ring-num { font-family:'Baloo 2',cursive; font-size:38px; font-weight:800; line-height:1; }
.ring-num small { font-size:16px; color:var(--muted); }
.ring-title { font-family:'Baloo 2',cursive; font-size:19px; font-weight:800; }
.ring-verdict { font-size:14px; font-weight:800; }
.ring-best { display:inline-block; background:linear-gradient(120deg,var(--lav),#FF8FB8); color:#fff; font-size:10.5px; font-weight:800; letter-spacing:1.2px; padding:3px 12px; border-radius:20px; }
.good { color:var(--leaf); } .warn { color:#C98A00; } .bad { color:var(--coral); }

.risk-card { border-radius:22px; padding:18px 22px; margin:8px 0; border:1px solid; }
.risk-Low { background:#E8F8EF; border-color:#B7E6CB; } .risk-Moderate { background:#FFF5D8; border-color:#FFDD8A; }
.risk-High { background:#FFE8E5; border-color:#FFB9B1; }
.risk-pill { display:inline-block; border-radius:20px; padding:4px 14px; font-size:12px; font-weight:800; letter-spacing:1px; color:#fff; }
.pill-Low { background:var(--leaf); } .pill-Moderate { background:#E39B00; } .pill-High { background:var(--coral); }
.risk-card h3 { margin:10px 0 2px 0; font-size:22px; }

.verdict { border-radius:28px; padding:28px 32px; margin:12px 0 18px 0; border:2px solid; box-shadow:0 18px 40px rgba(59,42,74,.08); animation:rise .5s ease both; }
.verdict.good { background:linear-gradient(120deg,#DDF6E7,#F4FFF8); border-color:#2FAE66; }
.verdict.warn { background:linear-gradient(120deg,#FFF1C9,#FFFAEA); border-color:#FFC94D; }
.verdict.bad { background:linear-gradient(120deg,#FFDDD9,#FFF4F2); border-color:#FF6B5B; }
.v-label { font-size:12px; font-weight:800; letter-spacing:2px; color:var(--muted); }
.v-head { font-family:'Baloo 2',cursive; font-size:40px; font-weight:800; line-height:1.1; margin:6px 0 8px 0; }
.v-reason { font-size:17px; font-weight:700; color:#4A3A5A; margin-bottom:14px; }
.chips { display:flex; flex-wrap:wrap; gap:10px; margin:8px 0; }
.chip { background:#fff; border:2px solid var(--line); border-radius:16px; padding:8px 16px; font-weight:800; font-size:15px; }
.chip b { font-family:'Baloo 2',cursive; font-size:22px; margin-left:6px; }
.c-good { border-color:#2FAE66; } .c-warn { border-color:#FFC94D; } .c-bad { border-color:#FF6B5B; }
.r-Low { background:#E5F8EC; border-color:#2FAE66; } .r-Moderate { background:#FFF4D2; border-color:#FFC94D; } .r-High { background:#FFE5E2; border-color:#FF6B5B; }
.v-risks { margin-top:14px; padding:14px 18px; background:rgba(255,255,255,.78); border-radius:16px; }
.v-risks li { margin:3px 0; font-weight:600; color:#4A3A5A; font-size:14.5px; }
.disclaimer { background:var(--peach); border:1px solid #FFD9BF; border-radius:16px; padding:14px 18px; color:#6A4E5E; font-size:13.5px; line-height:1.6; margin-top:14px; font-weight:600; }
.site-footer { margin-top:28px; background:#fff; border:1px solid var(--line); border-radius:24px; padding:20px 28px; }
@media (max-width:820px) { .hero { flex-direction:column; } .hero h1 { font-size:36px; } }
</style>
""", unsafe_allow_html=True)

for k, v in {"nutrients": None, "ocr_text": "", "ingredients_text": "",
             "analysis": None, "scan_id": 0}.items():
    st.session_state.setdefault(k, v)


# ------------------------------------------------------------------ helpers
@st.cache_resource
def get_reader():
    return easyocr.Reader(["en"], gpu=False)


@st.cache_data(show_spinner=False)
def run_ocr(data: bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as f:
        f.write(data)
    return " ".join(get_reader().readtext(f.name, detail=0))


def to_engine(raw, per100, serving_g):
    t = pipeline.clean(raw)
    n = pipeline.extract(raw)
    added, trans = pipeline.grab(t, r"added\s*sugars?"), pipeline.grab(t, r"trans")
    n["added_sugar"] = added[0] if added else 0.0
    n["trans_fat"] = trans[0] if trans else 0.0
    s = serving_g / 100 if per100 else 1.0
    return {"calories": n["kcal"] * s, "protein": n["protein"] * s, "carbs": n["carbs"] * s,
            "sugar": n["sugar"] * s, "added_sugar": n["added_sugar"] * s, "fat": n["fat"] * s,
            "saturated_fat": n["sat_fat"] * s, "trans_fat": n["trans_fat"] * s,
            "sodium": n["sodium"] * 1000 * s, "fiber": n["fiber"] * s, "serving_size": serving_g}


def ring_color(score):
    return "#2FAE66" if score >= 65 else "#FFC94D" if score >= 45 else "#FF6B5B"


def score_ring(title, score, verdict, tone, is_best=False):
    badge = '<div class="ring-best">BEST MATCH</div>' if is_best else '<div style="height:24px"></div>'
    return f"""<div class="card ring-wrap">{badge}
      <div class="ring" style="background:conic-gradient({ring_color(score)} {score}%, #F4EADD 0);">
        <div class="ring-inner"><div class="ring-num">{score}<small>%</small></div></div></div>
      <div class="ring-title">{title}</div><div class="ring-verdict {tone}">{verdict}</div></div>"""


def build_final(res):
    sc, con = res["scores"], res["concerns"]
    ov = sc["overall"]
    tone = "good" if ov >= 65 else "warn" if ov >= 45 else "bad"
    icon, head = {"good": ("✅", "Good pick"), "warn": ("🟡", "Okay in moderation"),
                  "bad": ("🛑", "Best as an occasional treat")}[tone]
    names = {"muscle_gain": "Muscle gain", "fat_loss": "Weight loss", "overall": "Everyday health"}
    reason = ("No goal scored well on this label." if res["profile"] == "Occasional treat"
              else f"{res['profile']}. Strongest for {names[res['best']].lower()}.")
    risks = [x.replace("**", "") for x in con["cancer"]["notes"] + con["reproductive"]["notes"]
             if not x.startswith("Good fibre")]
    return {"tone": tone, "icon": icon, "headline": head, "reason": reason, "risks": risks,
            "goals": [{"name": names[k], "score": sc[k]} for k in ("muscle_gain", "fat_loss", "overall")],
            "cancer": con["cancer"]["level"], "reproductive": con["reproductive"]["level"],
            "scan_done": con["ingredient_scan_done"]}


def render_verdict(res):
    f = build_final(res)
    tone_of = lambda s: "c-good" if s >= 65 else "c-warn" if s >= 45 else "c-bad"
    chips = "".join(f'<div class="chip {tone_of(g["score"])}">{g["name"]}<b>{g["score"]}%</b></div>'
                    for g in f["goals"])
    risk_chips = (f'<div class="chip r-{f["cancer"]}">🧬 Cancer-related: <b>{f["cancer"]}</b></div>'
                  f'<div class="chip r-{f["reproductive"]}">🌸 Reproductive: <b>{f["reproductive"]}</b></div>')
    if f["risks"]:
        items = "".join(f"<li>{html.escape(r)}</li>" for r in f["risks"])
        risks = f'<div class="v-risks"><b>⚠️ Things to know</b><ul>{items}</ul></div>'
    else:
        risks = '<div class="v-risks"><b>✅ No major risks found on this label.</b></div>'
    note = "" if f["scan_done"] else '<div style="margin-top:10px;font-size:13px;color:#7C6C8A;">Add the ingredients list for a fuller risk check.</div>'
    st.markdown(f"""<div class="verdict {f['tone']}"><div class="v-label">TATVA'S FINAL VERDICT</div>
      <div class="v-head">{f['icon']} {f['headline']}</div><div class="v-reason">{html.escape(f['reason'])}</div>
      <div class="chips">{chips}</div><div class="chips">{risk_chips}</div>{risks}{note}</div>""",
                unsafe_allow_html=True)


# ------------------------------------------------------------------ header
st.markdown("""
<div class="topbar"><div class="brand"><div class="logo">🥗</div>Tatva <small>Know what is inside</small></div></div>
<div class="hero">
  <div class="hero-left"><span class="hero-badge">✨ SCAN · SCORE · SNACK SMART</span>
    <h1>What is <span class="grad">really</span><br>in your snack?</h1>
    <p>Snap a nutrition label and Tatva tells you whether it suits muscle gain or weight loss, and flags
    ingredients linked to cancer and reproductive-health concerns.</p>
    <span class="tag">💪 Muscle gain</span><span class="tag">🔥 Weight loss</span>
    <span class="tag">🧬 Cancer screen</span><span class="tag">🌸 Fertility screen</span></div>
  <div class="hero-right"><div class="mascot">🥑</div></div>
</div>
""", unsafe_allow_html=True)

tab_scan, tab_res, tab_guide = st.tabs(["📸  SCAN FOOD", "🏆  MY RESULTS", "🔎  LABEL SCHOOL"])

# ------------------------------------------------------------------ scan
with tab_scan:
    st.markdown('<div class="section-title">Scan your food label</div>'
                '<div class="section-subtitle">Upload a clear photo showing the nutrition table and, '
                'if possible, the ingredients list.</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    basis = c1.radio("Label values are", ["Per serving", "Per 100g"], horizontal=True)
    serving_g = 30.0
    if basis == "Per 100g":
        serving_g = c2.number_input("Your serving size (g)", value=30.0, min_value=1.0, step=5.0)

    up = st.file_uploader("Upload nutrition label", type=["png", "jpg", "jpeg", "webp"])
    if up is not None:
        a, b = st.columns(2)
        a.image(up, caption="Uploaded label", use_container_width=True)
        with b:
            st.markdown('<div class="card soft"><div class="small-label">What happens next</div>'
                        '<p style="margin:8px 0 0 0;">Tatva reads the label, lets you fix any numbers, '
                        'then scores the snack. No goal needed.</p></div>', unsafe_allow_html=True)
            if st.button("🔍  Read Nutrition Label", use_container_width=True):
                with st.spinner("Reading the label... the first scan can take a couple of minutes."):
                    try:
                        raw = run_ocr(up.getvalue())
                        st.session_state.ocr_text = raw
                        st.session_state.nutrients = to_engine(raw, basis == "Per 100g", serving_g)
                        st.session_state.analysis = None
                        st.session_state.scan_id += 1
                        st.success("Label scanned. Review the values below.")
                    except Exception as e:
                        st.error("The label could not be read. Try a clearer image.")
                        st.caption(f"Technical detail: {e}")

    if st.button("✍️  Skip scanning: type the values myself"):
        st.session_state.nutrients = {k: 0.0 for k in
            ["calories", "protein", "carbs", "sugar", "added_sugar", "fat", "saturated_fat",
             "trans_fat", "sodium", "fiber"]} | {"serving_size": 30.0}
        st.session_state.ocr_text = ""
        st.session_state.analysis = None
        st.session_state.scan_id += 1

    if st.session_state.nutrients is not None:
        st.markdown("---")
        st.markdown("### 📝 Check the numbers")
        st.warning("OCR can misread digits or mix up per-serving and per-100 g columns. "
                   "Compare with the package before scoring.")
        labels = {"calories": "Calories (kcal)", "protein": "Protein (g)", "carbs": "Carbohydrates (g)",
                  "sugar": "Total sugars (g)", "added_sugar": "Added sugars (g)", "fat": "Total fat (g)",
                  "saturated_fat": "Saturated fat (g)", "trans_fat": "Trans fat (g)",
                  "sodium": "Sodium (mg)", "fiber": "Dietary fiber (g)", "serving_size": "Serving size (g)"}
        with st.form("review"):
            cols = st.columns(3)
            edited = {}
            for i, (k, lab) in enumerate(labels.items()):
                with cols[i % 3]:
                    edited[k] = st.number_input(lab, min_value=0.0,
                                                value=float(st.session_state.nutrients.get(k, 0.0)),
                                                step=0.5, key=f"e_{k}_{st.session_state.scan_id}")
            st.markdown("#### Ingredients (optional, powers the safety screen)")
            ing = st.text_area("Ingredients", value=st.session_state.ingredients_text, height=100,
                               placeholder="e.g. Wheat flour, palm oil, sugar, hydrogenated vegetable fat, BHA...",
                               label_visibility="collapsed")
            if st.form_submit_button("✅  Confirm & Score", use_container_width=True):
                st.session_state.nutrients = edited
                st.session_state.ingredients_text = ing
                try:
                    st.session_state.analysis = analyze(edited, f"{st.session_state.ocr_text}\n{ing}")
                except Exception as e:
                    st.error("Analysis could not be completed.")
                    st.caption(f"Technical detail: {e}")

        with st.expander("View text detected by OCR"):
            st.text(st.session_state.ocr_text or "No extracted text available.")

        if st.session_state.analysis is not None:
            st.markdown("---")
            render_verdict(st.session_state.analysis)
            st.caption("Full details are in the MY RESULTS tab.")

# ------------------------------------------------------------------ results
with tab_res:
    st.markdown('<div class="section-title">Your Tatva report</div>'
                '<div class="section-subtitle">Scores out of 100% for what this snack does for your body.</div>',
                unsafe_allow_html=True)
    res = st.session_state.analysis
    if res is None:
        st.markdown('<div class="card"><h3 style="margin-top:0;">Nothing to show yet 🌱</h3>'
                    '<p style="color:#7C6C8A;">Scan a label and press <b>Confirm &amp; Score</b> in the SCAN tab.</p></div>',
                    unsafe_allow_html=True)
    else:
        n, sc, vd = st.session_state.nutrients, res["scores"], res["verdicts"]
        render_verdict(res)

        line = {"muscle_gain": "Its protein and nutrient quality make it most useful for building muscle.",
                "fat_loss": "Its calories, fibre and sugar make it most useful when managing weight.",
                "overall": "It is most useful as a generally balanced snack."}[res["best"]]
        if res["profile"] == "Occasional treat":
            line = "No goal scored well. Best kept as an occasional treat."
        st.markdown(f'<div class="profile"><div class="small-label">TATVA\'S READ</div>'
                    f'<h2>{res["profile"]}</h2><p>{line}</p></div>', unsafe_allow_html=True)

        cols = st.columns(3)
        for col, title, key in [(cols[0], "💪 Muscle gain", "muscle_gain"),
                                (cols[1], "🔥 Weight / fat loss", "fat_loss"),
                                (cols[2], "🌿 Overall health", "overall")]:
            verdict, tone = vd[key]
            col.markdown(score_ring(title, sc[key], verdict, tone,
                                    key == res["best"] and res["profile"] != "Occasional treat"),
                         unsafe_allow_html=True)

        ml = res.get("ml", {})
        if ml.get("available"):
            st.markdown("### 🤖 ML Nutri-Score prediction")
            gc = {"A": "#2FAE66", "B": "#9ACD32", "C": "#FFC94D", "D": "#FF8A3D", "E": "#FF6B5B"}
            m1, m2 = st.columns([1, 2])
            m1.markdown(f'<div class="card" style="text-align:center;"><div class="small-label">PREDICTED GRADE</div>'
                        f'<div style="width:92px;height:92px;border-radius:50%;background:{gc.get(ml["grade"], "#999")};'
                        f'margin:12px auto;display:flex;align-items:center;justify-content:center;font-size:48px;'
                        f'font-weight:800;color:#fff;">{ml["grade"]}</div>'
                        f'<div style="color:#7C6C8A;font-size:13.5px;">Confidence {ml["confidence"]:g}%</div></div>',
                        unsafe_allow_html=True)
            bars = "".join(
                f'<div style="display:flex;align-items:center;gap:10px;margin:7px 0;"><div style="width:22px;font-weight:800;">{g.upper()}</div>'
                f'<div style="flex:1;background:#F4E8D8;border-radius:8px;height:14px;overflow:hidden;">'
                f'<div style="width:{ml["probabilities"].get(g, 0)}%;background:{gc[g.upper()]};height:100%;"></div></div>'
                f'<div style="width:54px;text-align:right;font-size:13px;color:#7C6C8A;">{ml["probabilities"].get(g, 0):g}%</div></div>'
                for g in "abcde")
            m2.markdown(f'<div class="card"><div class="small-label">GRADE PROBABILITIES</div>{bars}</div>',
                        unsafe_allow_html=True)

        st.markdown("### Nutrition at a glance")
        items = [("Calories", "calories", "kcal"), ("Protein", "protein", "g"), ("Total sugar", "sugar", "g"),
                 ("Fiber", "fiber", "g"), ("Total fat", "fat", "g"), ("Added sugar", "added_sugar", "g")]
        rows = [st.columns(3), st.columns(3)]
        for i, (lab, key, unit) in enumerate(items):
            rows[i // 3][i % 3].metric(lab, f"{float(n.get(key, 0)):g} {unit}")

        g_col, w_col = st.columns(2)
        with g_col:
            st.markdown("#### ✅ What works")
            for x in res["good"] or ["Nothing stands out as a strength."]:
                st.markdown(f"- {x}")
        with w_col:
            st.markdown("#### ⚠️ What to watch")
            for x in res["watch"] or ["No major flags on the nutrient values."]:
                st.markdown(f"- {x}")

        st.markdown("---")
        st.markdown("### 🛡️ Health-concern screen")
        con = res["concerns"]
        if not con["ingredient_scan_done"]:
            st.info("No ingredients list was detected, so this screen only used nutrient values.")
        r1, r2 = st.columns(2)
        for col, title, emoji, key, empty in [
                (r1, "Cancer-related indicators", "🧬", "cancer", "No recognised cancer-linked ingredients or nutrient patterns found."),
                (r2, "Reproductive-health indicators", "🌸", "reproductive", "No recognised reproductive-health risk indicators found.")]:
            d = con[key]
            with col:
                st.markdown(f'<div class="risk-card risk-{d["level"]}"><span class="risk-pill pill-{d["level"]}">'
                            f'{d["level"].upper()} CONCERN</span><h3>{emoji} {title}</h3></div>',
                            unsafe_allow_html=True)
                for note in d["notes"] or [empty]:
                    st.markdown(f"- {note}")
        if con["other_ingredients"]:
            st.markdown("#### Other ingredients worth a look")
            for o in con["other_ingredients"]:
                st.markdown(f"- **{o['name']}**: {o['why']}")

        st.markdown('<div class="disclaimer"><b>Please read:</b> a label cannot tell you whether a snack <i>is</i> '
                    'cancerous or will harm fertility. Tatva only flags ingredients and nutrient levels that IARC/WHO, '
                    'EFSA, the FDA and the WCRF have linked to higher risk. Scores are an educational estimate, not a '
                    'medical rating. For health conditions, pregnancy or fertility planning, speak to a doctor or '
                    'registered dietitian.</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ guide
with tab_guide:
    st.markdown('<div class="section-title">How to check a snack yourself</div>'
                '<div class="section-subtitle">Five checks that catch most real red flags.</div>',
                unsafe_allow_html=True)
    g1, g2 = st.columns(2)
    g1.markdown("""
    <div class="card"><div class="small-label">STEP 1</div><h4>Read the ingredients, not the front</h4>
    <p>Ingredients are listed from most to least. If sugar, refined flour or palm oil come first, that is mostly what you are eating.</p></div>
    <div class="card"><div class="small-label">STEP 2</div><h4>Look for cancer-linked additives</h4>
    <p>Nitrites/nitrates (E249-E252) in cured meats, <b>potassium bromate (E924)</b>, <b>BHA (E320)</b>,
    <b>titanium dioxide (E171)</b>, <b>caramel colour IV (E150d)</b>, <b>aspartame (E951)</b>.</p></div>
    <div class="card"><div class="small-label">STEP 3</div><h4>Find trans fat</h4>
    <p>Even if the label says 0 g, "partially hydrogenated oil" or "vanaspati" means some is present.</p></div>
    """, unsafe_allow_html=True)
    g2.markdown("""
    <div class="card"><div class="small-label">STEP 4</div><h4>Check sugar and salt per serving</h4>
    <p><b>Added sugar:</b> under 5 g is low, over 15 g is high.<br><b>Sodium:</b> under 140 mg is low, over 600 mg is high.</p></div>
    <div class="card"><div class="small-label">STEP 5</div><h4>Check the serving size</h4>
    <p>If you eat the whole packet, multiply every number by the number of servings.</p></div>
    <div class="card soft"><div class="small-label">GOOD TO KNOW</div><h4>Where a label cannot help</h4>
    <p>Acrylamide, packaging chemicals (BPA, phthalates) and pesticide residues are not on the label.</p></div>
    """, unsafe_allow_html=True)

st.markdown("""<div class="site-footer"><b style="font-family:'Baloo 2',cursive;font-size:22px;">🥗 Tatva</b><br>
<span style="color:#7C6C8A;font-size:13px;">Understand labels. Score snacks. Spot the red flags. An educational project, not medical advice.</span></div>""",
            unsafe_allow_html=True)