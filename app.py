import streamlit as st

import html

import llm_agent
from food_scanner import read_label, extract_nutrients
from tatva_engine import analyze


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Tatva",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------- STYLE ----------------
# Palette
#   ivory    #FBF7F0   page
#   sand     #F3ECDF   soft panels
#   ink      #1F2A44   text / hero
#   saffron  #E07B39   accent
#   teal     #1E8A7A   good
#   amber    #D9A21B   caution
#   brick    #C4453A   bad

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #FFFBF6;
    --card: #FFFFFF;
    --line: #F1E6D8;
    --ink: #3B2A4A;
    --muted: #7C6C8A;
    --coral: #FF6B5B;
    --orange: #FF9A3D;
    --peach: #FFEDE0;
    --mint: #2BBF9B;
    --leaf: #2FAE66;
    --lav: #8B7CF6;
    --lav-soft: #EFECFF;
    --butter: #FFC94D;
    --butter-soft: #FFF4D6;
    --pink: #FF8FB8;
    --sky: #4DB8EA;
}

/* ---------- base: no black areas, nothing sticky ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"],
[data-testid="stMain"], [data-testid="stMainBlockContainer"], section.main, .main {
    background: var(--bg) !important;
    color: var(--ink);
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.stApp {
    background:
        radial-gradient(800px 380px at 100% -5%, #FFE6D6 0%, rgba(255,230,214,0) 65%),
        radial-gradient(700px 380px at -5% 8%, #EEEAFF 0%, rgba(238,234,255,0) 65%),
        var(--bg) !important;
}
[data-testid="stHeader"], header[data-testid="stHeader"], header {
    position: absolute !important; background: transparent !important;
    height: 0 !important; min-height: 0 !important;
}
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"],
#MainMenu, footer, [data-testid="stSidebarCollapsedControl"] { display: none !important; }
[data-testid="stBottom"], [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {
    background: var(--bg) !important;
}
.block-container { max-width: 1160px; padding-top: 1.2rem; padding-bottom: 2rem; }

h1, h2, h3, h4 { color: var(--ink); font-family: 'Baloo 2', cursive; letter-spacing: -.2px; }
p, li, label, span { color: var(--ink); }

@keyframes rise { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes bob { 0%,100% { transform: translateY(0) rotate(-3deg); } 50% { transform: translateY(-10px) rotate(3deg); } }
@keyframes floaty { 0%,100% { transform: translateY(0) rotate(-8deg); } 50% { transform: translateY(-12px) rotate(8deg); } }
@keyframes slide { from { transform: translateX(0); } to { transform: translateX(-50%); } }

/* ---------- top bar ---------- */
.topbar { display: flex; align-items: center; justify-content: space-between; margin-bottom: 4px; }
.brand { display: flex; align-items: center; gap: 12px; font-family: 'Baloo 2', cursive; font-size: 34px; font-weight: 800; color: var(--ink); line-height: 1; }
.brand .logo {
    width: 48px; height: 48px; border-radius: 15px; font-size: 27px;
    background: linear-gradient(135deg, #FFD36E, var(--coral));
    display: flex; align-items: center; justify-content: center;
    box-shadow: 0 8px 18px rgba(255,107,91,.3); transform: rotate(-6deg);
}
.brand small { font-family: 'Plus Jakarta Sans', sans-serif; font-size: 11.5px; font-weight: 800; letter-spacing: 2px; color: var(--coral); text-transform: uppercase; margin-left: 4px; }
.pill-note {
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 999px; padding: 8px 16px;
    font-size: 13px; font-weight: 700; color: var(--muted); box-shadow: 0 4px 12px rgba(59,42,74,.05);
}

/* ---------- hero ---------- */
.hero {
    background: linear-gradient(135deg, #FFFFFF 0%, #FFF0E4 100%);
    border: 1px solid var(--line); border-radius: 32px; padding: 38px 44px; margin: 16px 0 16px 0;
    display: flex; align-items: center; gap: 20px; position: relative; overflow: hidden;
    box-shadow: 0 22px 50px rgba(255,107,91,.12); animation: rise .6s ease both;
}
.hero::before { content: ""; position: absolute; width: 320px; height: 320px; border-radius: 50%; right: -80px; top: -110px; background: radial-gradient(circle, rgba(139,124,246,.22), rgba(139,124,246,0) 70%); }
.hero::after { content: ""; position: absolute; width: 260px; height: 260px; border-radius: 50%; right: 140px; bottom: -150px; background: radial-gradient(circle, rgba(255,201,77,.35), rgba(255,201,77,0) 70%); }
.hero-left { flex: 1.35; position: relative; z-index: 1; }
.hero-badge {
    display: inline-block; background: var(--lav-soft); color: #5B4BD5; border-radius: 999px;
    padding: 6px 14px; font-weight: 800; font-size: 12px; letter-spacing: .8px;
}
.hero h1 { font-size: 52px; font-weight: 800; line-height: 1.05; margin: 14px 0 12px 0; color: var(--ink); }
.hero h1 .grad { background: linear-gradient(90deg, var(--coral), var(--orange)); -webkit-background-clip: text; background-clip: text; color: transparent; -webkit-text-fill-color: transparent; }
.hero p { font-size: 16.5px; line-height: 1.7; color: #5E4E6E; max-width: 560px; margin: 0 0 16px 0; font-weight: 500; }
.tags { display: flex; flex-wrap: wrap; gap: 8px; }
.tag { background: #FFFFFF; border: 1px solid var(--line); border-radius: 999px; padding: 6px 13px; font-size: 13px; font-weight: 700; color: var(--ink); box-shadow: 0 3px 8px rgba(59,42,74,.04); }
.hero-right { flex: 1; position: relative; min-height: 250px; z-index: 1; }
.mascot { position: absolute; left: 50%; top: 50%; transform: translate(-50%,-45%); font-size: 128px; animation: bob 3.6s ease-in-out infinite; filter: drop-shadow(0 14px 14px rgba(47,174,102,.25)); }
.bubble {
    position: absolute; left: 6%; top: 4px; background: #FFFFFF; border: 2px solid var(--line);
    border-radius: 18px 18px 18px 4px; padding: 9px 14px; font-weight: 800; font-size: 13.5px;
    box-shadow: 0 8px 20px rgba(59,42,74,.08); color: var(--ink);
}
.fe { position: absolute; font-size: 34px; animation: floaty 4.5s ease-in-out infinite; }
.fe1 { right: 4%; top: 6%; } .fe2 { left: 2%; bottom: 14%; animation-delay: .8s; font-size: 30px; }
.fe3 { right: 8%; bottom: 8%; animation-delay: 1.6s; font-size: 38px; } .fe4 { left: 30%; bottom: 0; animation-delay: 2.2s; font-size: 28px; }

/* ---------- how it works ---------- */
.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 8px 0 20px 0; }
.step { background: #FFFFFF; border: 1px solid var(--line); border-radius: 20px; padding: 16px 18px; display: flex; gap: 14px; align-items: center; box-shadow: 0 8px 22px rgba(59,42,74,.05); animation: rise .6s ease both; }
.step .n { width: 46px; height: 46px; border-radius: 15px; display: flex; align-items: center; justify-content: center; font-size: 23px; flex: none; }
.step:nth-child(1) .n { background: var(--peach); } .step:nth-child(2) .n { background: var(--butter-soft); } .step:nth-child(3) .n { background: #DDF6EC; }
.step b { font-family: 'Baloo 2', cursive; font-size: 17px; display: block; line-height: 1.2; }
.step span { font-size: 13px; color: var(--muted); font-weight: 600; }

.ticker { overflow: hidden; background: #FFFFFF; border: 1px solid var(--line); border-radius: 16px; margin-bottom: 18px; }
.ticker .track { display: inline-block; white-space: nowrap; font-size: 24px; padding: 8px 0; animation: slide 32s linear infinite; }

.section-title { font-family: 'Baloo 2', cursive; font-size: 30px; font-weight: 800; color: var(--ink); margin: 6px 0 2px 0; }
.section-subtitle { color: var(--muted); font-size: 15px; margin-bottom: 18px; font-weight: 600; }
.small-label { color: var(--muted); font-size: 11.5px; font-weight: 800; letter-spacing: 1.5px; text-transform: uppercase; }

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 6px; background: #FFFFFF; padding: 6px; border-radius: 18px; border: 1px solid var(--line); box-shadow: 0 6px 16px rgba(59,42,74,.05); }
.stTabs [data-baseweb="tab"] { height: 48px; border-radius: 13px; padding: 0 22px; background: transparent; color: var(--muted); font-weight: 800; font-size: 14.5px; }
.stTabs [aria-selected="true"] { background: linear-gradient(120deg, var(--coral), var(--orange)) !important; color: #FFFFFF !important; box-shadow: 0 8px 18px rgba(255,107,91,.32); }
.stTabs [aria-selected="true"] p { color: #FFFFFF !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none !important; }

/* ---------- buttons ---------- */
.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(120deg, #25B58F, #3FD0A5); color: #FFFFFF; border: none;
    border-radius: 14px; min-height: 50px; padding: 10px 22px; font-size: 16px; font-weight: 800;
    font-family: 'Baloo 2', cursive; transition: all .2s ease; box-shadow: 0 10px 22px rgba(43,191,155,.35);
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    background: linear-gradient(120deg, #1FA680, #35C79B); color: #FFFFFF; border: none;
    transform: translateY(-2px); box-shadow: 0 14px 26px rgba(43,191,155,.4);
}
.stButton > button p, .stFormSubmitButton > button p { color: #FFFFFF !important; }

/* ---------- inputs ---------- */
[data-testid="stFileUploader"] { background: #FFFFFF; border: 2px dashed #FFB88A; border-radius: 22px; padding: 14px; }
[data-testid="stFileUploader"] section { background: var(--bg) !important; border-radius: 14px; }
[data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span { color: var(--muted); }
[data-testid="stFileUploader"] button { background: var(--lav); color: #FFFFFF; border: none; border-radius: 10px; }
[data-testid="stNumberInput"] input, textarea, [data-baseweb="input"] input, [data-baseweb="textarea"] textarea { background: #FFFFFF !important; color: var(--ink) !important; }
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="base-input"] { background: #FFFFFF !important; border-color: var(--line) !important; border-radius: 12px !important; }
[data-testid="stNumberInput"] button { background: var(--peach) !important; color: var(--ink) !important; }
[data-testid="stForm"] { background: #FFFFFF; border: 1px solid var(--line); border-radius: 22px; padding: 22px; box-shadow: 0 10px 26px rgba(59,42,74,.05); }
[data-testid="stExpander"] { background: #FFFFFF; border: 1px solid var(--line); border-radius: 16px; }
[data-testid="stExpander"] summary { color: var(--ink); }
div[data-testid="stAlert"] { border-radius: 14px; }

/* ---------- cards ---------- */
.card { background: #FFFFFF; border: 1px solid var(--line); border-radius: 22px; padding: 22px; margin: 8px 0; box-shadow: 0 10px 26px rgba(59,42,74,.06); animation: rise .5s ease both; transition: transform .2s ease, box-shadow .2s ease; }
.card:hover { transform: translateY(-3px); box-shadow: 0 16px 32px rgba(59,42,74,.1); }
.card.soft { background: var(--peach); box-shadow: none; border-color: #FFD9BF; }
.card.soft:hover { transform: none; box-shadow: none; }

.profile { background: linear-gradient(120deg, #FFF4D6, #FFE6EF); border: 1px solid #FFE0A3; border-radius: 24px; padding: 22px 28px; margin: 10px 0 18px 0; animation: rise .5s ease both; }
.profile h2 { font-family: 'Baloo 2', cursive; margin: 4px 0; font-size: 32px; }
.profile p { color: #6A4E5E; margin: 0; font-size: 15.5px; font-weight: 600; }

/* ---------- score rings ---------- */
.ring-wrap { text-align: center; }
.ring { --p: 0; --c: var(--leaf); width: 150px; height: 150px; border-radius: 50%; margin: 6px auto 10px auto; background: conic-gradient(var(--c) calc(var(--p) * 1%), #F4EADD 0); display: flex; align-items: center; justify-content: center; }
.ring-inner { width: 114px; height: 114px; border-radius: 50%; background: #FFFFFF; display: flex; align-items: center; justify-content: center; box-shadow: inset 0 2px 8px rgba(59,42,74,.06); }
.ring-num { font-family: 'Baloo 2', cursive; font-size: 38px; font-weight: 800; color: var(--ink); line-height: 1; }
.ring-num small { font-size: 16px; font-weight: 700; color: var(--muted); }
.ring-title { font-family: 'Baloo 2', cursive; font-size: 19px; font-weight: 800; color: var(--ink); }
.ring-verdict { font-size: 14px; font-weight: 800; margin-top: 2px; }
.ring-best { display: inline-block; background: linear-gradient(120deg, var(--lav), var(--pink)); color: #FFFFFF; font-size: 10.5px; font-weight: 800; letter-spacing: 1.2px; padding: 3px 12px; border-radius: 20px; margin-bottom: 4px; }
.good { color: var(--leaf); } .warn { color: #C98A00; } .bad { color: var(--coral); }

/* ---------- risk cards ---------- */
.risk-card { border-radius: 22px; padding: 20px 22px; margin: 8px 0; border: 1px solid; }
.risk-Low { background: #E8F8EF; border-color: #B7E6CB; }
.risk-Moderate { background: #FFF5D8; border-color: #FFDD8A; }
.risk-High { background: #FFE8E5; border-color: #FFB9B1; }
.risk-pill { display: inline-block; border-radius: 20px; padding: 4px 14px; font-size: 12px; font-weight: 800; letter-spacing: 1px; color: #FFFFFF; }
.pill-Low { background: var(--leaf); } .pill-Moderate { background: #E39B00; } .pill-High { background: var(--coral); }
.risk-card h3 { margin: 10px 0 4px 0; font-size: 22px; }

/* ---------- metric tiles ---------- */
[data-testid="stMetric"] { border-radius: 20px; padding: 16px 18px; border: 1px solid transparent; box-shadow: 0 8px 20px rgba(59,42,74,.05); }
[data-testid="stMetricLabel"] p { font-weight: 800; color: var(--ink); }
[data-testid="stMetricValue"] { font-family: 'Baloo 2', cursive; font-weight: 800; color: var(--ink); }
[data-testid="stColumn"]:nth-child(1) [data-testid="stMetric"] { background: #FFE9E5; border-color: #FFCFC8; }
[data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] { background: #E6F7EE; border-color: #BDE8D0; }
[data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] { background: #FFF3D2; border-color: #FFE19A; }

/* ---------- FINAL VERDICT banner ---------- */
.verdict { border-radius: 28px; padding: 28px 32px; margin: 12px 0 18px 0; border: 2px solid; position: relative; box-shadow: 0 18px 40px rgba(59,42,74,.08); animation: rise .5s ease both; }
.verdict.good { background: linear-gradient(120deg, #DDF6E7, #F4FFF8); border-color: #2FAE66; }
.verdict.warn { background: linear-gradient(120deg, #FFF1C9, #FFFAEA); border-color: #FFC94D; }
.verdict.bad  { background: linear-gradient(120deg, #FFDDD9, #FFF4F2); border-color: #FF6B5B; }
.verdict .v-label { font-size: 12px; font-weight: 800; letter-spacing: 2px; color: var(--muted); }
.verdict .v-head { font-family: 'Baloo 2', cursive; font-size: 42px; font-weight: 800; line-height: 1.1; margin: 6px 0 8px 0; color: var(--ink); }
.verdict .v-reason { font-size: 17px; font-weight: 700; color: #4A3A5A; margin-bottom: 16px; }
.chips { display: flex; flex-wrap: wrap; gap: 10px; margin: 8px 0; }
.chip { background: #FFFFFF; border: 2px solid var(--line); border-radius: 16px; padding: 8px 16px; font-weight: 800; font-size: 15px; color: var(--ink); }
.chip b { font-family: 'Baloo 2', cursive; font-size: 22px; margin-left: 6px; }
.chip.c-good { border-color: #2FAE66; } .chip.c-warn { border-color: #FFC94D; } .chip.c-bad { border-color: #FF6B5B; }
.chip.best { background: var(--ink); color: #FFFFFF; border-color: var(--ink); }
.chip.r-Low { background: #E5F8EC; border-color: #2FAE66; }
.chip.r-Moderate { background: #FFF4D2; border-color: #FFC94D; }
.chip.r-High { background: #FFE5E2; border-color: #FF6B5B; }
.v-risks { margin: 14px 0 0 0; padding: 14px 18px; background: rgba(255,255,255,.78); border-radius: 16px; }
.v-risks .t { font-weight: 800; margin-bottom: 4px; }
.v-risks ul { margin: 4px 0 0 18px; padding: 0; }
.v-risks li { margin: 3px 0; font-weight: 600; color: #4A3A5A; font-size: 14.5px; }

.disclaimer { background: var(--peach); border: 1px solid #FFD9BF; border-radius: 16px; padding: 14px 18px; color: #6A4E5E; font-size: 13.5px; line-height: 1.6; margin-top: 14px; font-weight: 600; }

/* ---------- footer ---------- */
.site-footer { margin-top: 28px; background: #FFFFFF; border: 1px solid var(--line); border-radius: 24px; padding: 22px 28px; display: flex; justify-content: space-between; align-items: center; gap: 20px; flex-wrap: wrap; box-shadow: 0 10px 26px rgba(59,42,74,.05); }
.site-footer .fb { font-family: 'Baloo 2', cursive; font-size: 22px; font-weight: 800; }
.site-footer .ft { color: var(--muted); font-size: 13px; font-weight: 600; margin-top: 2px; }
.site-footer .src { display: flex; gap: 8px; flex-wrap: wrap; }
.site-footer .src span { background: var(--lav-soft); color: #5B4BD5; border-radius: 999px; padding: 5px 12px; font-size: 12px; font-weight: 800; }
hr { border-color: var(--line); }

@media (max-width: 820px) {
    .hero { flex-direction: column; padding: 28px 24px; }
    .hero h1 { font-size: 38px; }
    .hero-right { min-height: 200px; width: 100%; }
    .steps { grid-template-columns: 1fr; }
    .verdict .v-head { font-size: 32px; }
}
</style>
""", unsafe_allow_html=True)


# ---------------- SESSION STATE ----------------

defaults = {
    "nutrients": None,
    "ocr_text": "",
    "ingredients_text": "",
    "analysis": None,
    "scan_id": 0,
    "agent_report": None,
    "chat": [],
    "extract_source": "",
    "ai_on": True,
    "language": "English",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ---------------- HELPERS ----------------

def ring_color(score):
    if score >= 65:
        return "#2FAE66"
    if score >= 45:
        return "#FFC94D"
    return "#FF6B5B"


def score_ring(title, score, verdict, tone, is_best=False):
    badge = '<div class="ring-best">BEST MATCH</div>' if is_best else '<div style="height:24px"></div>'
    return f"""
    <div class="card ring-wrap">
        {badge}
        <div class="ring" style="--p:{score}; --c:{ring_color(score)};">
            <div class="ring-inner">
                <div class="ring-num">{score}<small>%</small></div>
            </div>
        </div>
        <div class="ring-title">{title}</div>
        <div class="ring-verdict {tone}">{verdict}</div>
    </div>
    """


@st.cache_data(ttl=15, show_spinner=False)
def ai_status():
    return llm_agent.status()


def render_agent(report):
    """The Qwen agent's plain-language explanation, with the tool trace behind it."""
    if report is None:
        return
    n = report.narrative
    esc = html.escape
    good = "".join(f"<li>{esc(x)}</li>" for x in n.good_points)
    watch = "".join(f"<li>{esc(x)}</li>" for x in n.watch_points)
    tip = f'<p style="margin:10px 0 0 0;"><b>Tip:</b> {esc(n.serving_tip)}</p>' if n.serving_tip else ""
    st.markdown(f"""
    <div class="card" style="border-left:8px solid #8B7CF6;">
        <div class="small-label">TATVA AI · {esc(report.model)}</div>
        <p style="font-size:17px;font-weight:600;margin:8px 0 10px 0;">{esc(n.summary)}</p>
        <div style="display:flex;gap:28px;flex-wrap:wrap;">
            <div style="flex:1;min-width:220px;"><b>✅ Works</b><ul style="margin:4px 0 0 18px;">{good or '<li>Nothing stands out.</li>'}</ul></div>
            <div style="flex:1;min-width:220px;"><b>⚠️ Watch</b><ul style="margin:4px 0 0 18px;">{watch or '<li>No major flags.</li>'}</ul></div>
        </div>
        {tip}
    </div>
    """, unsafe_allow_html=True)
    with st.expander("How the AI agent decided"):
        st.markdown(
            "Qwen reads the label and calls tools. The scores, grade and risk levels come from "
            "those tools, never from the model's own text."
        )
        for line in report.trace:
            st.markdown(f"- {line}")


def render_verdict(result):
    """Big plain-language verdict: what the snack is good for + the risks."""
    f = result["final"]

    def tone_of(score):
        return "c-good" if score >= 65 else "c-warn" if score >= 45 else "c-bad"

    goal_keys = {"muscle_gain": "Muscle gain", "fat_loss": "Weight loss", "overall": "Everyday health"}
    best_name = goal_keys[f["best_goal"]]

    chips = ""
    for g in f["goals"]:
        extra = " best" if g["name"] == best_name and f["tone"] != "bad" else ""
        chips += f'<div class="chip {tone_of(g["score"])}{extra}">{g["name"]}<b>{g["score"]}%</b></div>'

    risk_chips = (
        f'<div class="chip r-{f["cancer"]}">🧬 Cancer-related risk: <b>{f["cancer"]}</b></div>'
        f'<div class="chip r-{f["reproductive"]}">🌸 Reproductive-health risk: <b>{f["reproductive"]}</b></div>'
    )

    if f["risks"]:
        items = "".join(f"<li>{r}</li>" for r in f["risks"])
        risks_html = f'<div class="v-risks"><div class="t">⚠️ Things to know</div><ul>{items}</ul></div>'
    else:
        risks_html = '<div class="v-risks"><div class="t">✅ No major risks found on this label.</div></div>'

    note = ""
    if not f["ingredient_scan_done"]:
        note = ('<div style="margin-top:10px;font-size:13px;color:#7C6C8A;font-weight:600;">'
                'Add the ingredients list for a fuller risk check.</div>')

    st.markdown(f"""
    <div class="verdict {f['tone']}">
        <div class="v-label">TATVA'S FINAL VERDICT</div>
        <div class="v-head">{f['icon']} {f['headline']}</div>
        <div class="v-reason">{f['reason']}</div>
        <div class="chips">{chips}</div>
        <div class="chips">{risk_chips}</div>
        {risks_html}
        {note}
    </div>
    """, unsafe_allow_html=True)


# ---------------- HEADER ----------------

st.markdown("""
<div class="topbar">
    <div class="brand"><div class="logo">🥗</div>Tatva <small>Know what is inside</small></div>
    <div class="pill-note">🌿 Smart snack scanner</div>
</div>

<div class="hero">
    <div class="hero-left">
        <span class="hero-badge">✨ SCAN · SCORE · SNACK SMART</span>
        <h1>What is <span class="grad">really</span><br>in your snack?</h1>
        <p>Snap a nutrition label and Tatva tells you in seconds whether it suits
        muscle gain or weight loss, and flags ingredients linked to cancer and
        reproductive-health concerns.</p>
        <div class="tags">
            <span class="tag">💪 Muscle gain</span>
            <span class="tag">🔥 Weight loss</span>
            <span class="tag">🧬 Cancer screen</span>
            <span class="tag">🌸 Fertility screen</span>
            <span class="tag">🤖 ML Nutri-Score</span>
            <span class="tag">🧠 Qwen AI agent</span>
        </div>
    </div>
    <div class="hero-right">
        <div class="bubble">Hi! Show me a label 👋</div>
        <div class="mascot">🥑</div>
        <span class="fe fe1">🍎</span><span class="fe fe2">🥕</span>
        <span class="fe fe3">🍇</span><span class="fe fe4">🥜</span>
    </div>
</div>

<div class="steps">
    <div class="step"><div class="n">📸</div><div><b>1. Snap</b><span>Upload your label photo</span></div></div>
    <div class="step"><div class="n">✍️</div><div><b>2. Check</b><span>Fix any misread numbers</span></div></div>
    <div class="step"><div class="n">🏆</div><div><b>3. Verdict</b><span>Scores and risks, instantly</span></div></div>
</div>
""", unsafe_allow_html=True)


tab_scan, tab_insights, tab_chat, tab_guide = st.tabs([
    "📸  SCAN FOOD",
    "🏆  MY RESULTS",
    "💬  ASK TATVA",
    "🔎  LABEL SCHOOL",
])


# ===================================================
# TAB 1: SCAN
# ===================================================

with tab_scan:

    st.markdown('<div class="section-title">Scan your food label</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Upload a clear photo of the nutrition panel. '
        'Include the ingredients list too if you can: it powers the safety screen.</div>',
        unsafe_allow_html=True,
    )

    _status = ai_status()
    with st.expander("🤖  AI engine: Qwen via Ollama", expanded=not _status["available"]):
        st.toggle("Use the Qwen AI agent (reads the label, explains the result, answers questions)", key="ai_on")
        st.selectbox("Explain in", ["English", "Hinglish"], key="language")
        if _status["available"]:
            st.success(_status["message"])
        else:
            st.warning(_status["message"] + " Tatva still works with its rule-based reader, "
                       "but without the AI explanation and chat.")
            st.code(f"ollama pull {llm_agent.MODEL}", language="bash")

    uploaded_file = st.file_uploader(
        "Upload nutrition label",
        type=["png", "jpg", "jpeg", "webp"],
        help="Use a clear, well-lit image showing the nutrition table.",
    )

    if uploaded_file is not None:

        img_col, btn_col = st.columns([1, 1])

        with img_col:
            st.image(uploaded_file, caption="Uploaded label", use_container_width=True)

        with btn_col:
            st.markdown(
                '<div class="card soft"><div class="small-label">What happens next</div>'
                '<p style="margin:8px 0 0 0;">Tatva reads the label, lets you correct any '
                'numbers, then scores the snack automatically. You do not need to pick a goal.</p></div>',
                unsafe_allow_html=True,
            )

            if st.button("🔍  Read Nutrition Label", use_container_width=True):
                with st.spinner("Reading the label... the very first scan downloads the OCR model "
                                "and can take 2-3 minutes. Later scans take about 20-40 seconds."):
                    try:
                        text = read_label(uploaded_file)

                        nutrients, source = None, "rule-based parser"
                        if st.session_state.ai_on and ai_status()["available"]:
                            try:
                                with st.spinner("Qwen is reading the extracted text..."):
                                    facts = llm_agent.extract_facts(text)
                                nutrients = facts.to_app_dict()
                                st.session_state.ingredients_text = facts.ingredients
                                source = f"Qwen ({llm_agent.MODEL}) with Pydantic checks"
                            except llm_agent.LLMError as e:
                                st.warning(f"Qwen could not read this label, so the rule-based parser was used. ({e})")
                        if nutrients is None:
                            nutrients = extract_nutrients(text)

                        st.session_state.ocr_text = text
                        st.session_state.nutrients = nutrients
                        st.session_state.extract_source = source
                        st.session_state.analysis = None
                        st.session_state.agent_report = None
                        st.session_state.scan_id += 1

                        st.success(f"Label scanned using the {source}. Review the values below.")
                    except Exception as e:
                        st.error("The label could not be read. Try a clearer image.")
                        st.caption(f"Technical detail: {e}")

    if st.button("✍️  Skip scanning: type the values myself"):
        st.session_state.nutrients = {
            "calories": 0.0, "protein": 0.0, "carbs": 0.0, "sugar": 0.0, "added_sugar": 0.0,
            "fat": 0.0, "saturated_fat": 0.0, "trans_fat": 0.0, "sodium": 0.0, "fiber": 0.0,
            "serving_size": 30.0,
        }
        st.session_state.ocr_text = ""
        st.session_state.analysis = None
        st.session_state.scan_id += 1

    if st.session_state.nutrients is not None:

        st.markdown("---")
        st.markdown("### 📝 Check the numbers")

        st.warning(
            "OCR can misread digits or mix up per-serving and per-100 g columns. "
            "Compare with the package before analysing."
        )

        nutrients = st.session_state.nutrients

        nutrient_names = [
            "calories", "protein", "carbs", "sugar", "added_sugar", "fat",
            "saturated_fat", "trans_fat", "sodium", "fiber", "serving_size",
        ]
        nutrient_labels = {
            "calories": "Calories (kcal)",
            "protein": "Protein (g)",
            "carbs": "Carbohydrates (g)",
            "sugar": "Total sugars (g)",
            "added_sugar": "Added sugars (g)",
            "fat": "Total fat (g)",
            "saturated_fat": "Saturated fat (g)",
            "trans_fat": "Trans fat (g)",
            "sodium": "Sodium (mg)",
            "fiber": "Dietary fiber (g)",
            "serving_size": "Serving size (g)",
        }

        with st.form("nutrition_review_form"):

            st.markdown("#### Values per serving")
            cols = st.columns(3)
            edited = {}

            for i, name in enumerate(nutrient_names):
                value = nutrients.get(name)
                try:
                    default_value = float(value) if value is not None else 0.0
                except (ValueError, TypeError):
                    default_value = 0.0

                with cols[i % 3]:
                    edited[name] = st.number_input(
                        nutrient_labels[name],
                        min_value=0.0,
                        value=default_value,
                        step=0.5,
                        key=f"edit_{name}_{st.session_state.scan_id}",
                    )

            st.markdown("#### Ingredients (optional, powers the safety screen)")
            ingredients_text = st.text_area(
                "Paste or type the ingredients list",
                value=st.session_state.ingredients_text,
                height=110,
                placeholder="e.g. Wheat flour, palm oil, sugar, hydrogenated vegetable fat, BHA, colour (E171)...",
                label_visibility="collapsed",
            )

            submitted = st.form_submit_button("✅  Confirm & Score", use_container_width=True)

            if submitted:
                st.session_state.nutrients = edited
                st.session_state.ingredients_text = ingredients_text
                full_text = f"{st.session_state.ocr_text}\n{ingredients_text}"

                try:
                    st.session_state.analysis = analyze(edited, full_text)
                except Exception as e:
                    st.error("Analysis could not be completed.")
                    st.caption(f"Technical detail: {e}")

                st.session_state.agent_report = None
                st.session_state.chat = []
                if st.session_state.analysis is not None and st.session_state.ai_on and ai_status()["available"]:
                    try:
                        with st.spinner("Tatva's AI agent is checking the label (can take a minute on a laptop)..."):
                            st.session_state.agent_report = llm_agent.run_agent(
                                edited, ingredients_text, st.session_state.language,
                                label_text=st.session_state.ocr_text,
                            )
                    except llm_agent.LLMError as e:
                        st.warning(f"The AI explanation is unavailable, but the scores below are complete. ({e})")

        with st.expander("View text detected by OCR"):
            st.text(st.session_state.ocr_text or "No extracted text available.")

        # the verdict appears right here, no need to switch tabs
        if st.session_state.analysis is not None:
            st.markdown("---")
            render_verdict(st.session_state.analysis)
            render_agent(st.session_state.agent_report)
            st.caption("Full details (score rings, ML grade, nutrient notes) are in the MY RESULTS tab.")


# ===================================================
# TAB 2: RESULTS
# ===================================================

with tab_insights:

    st.markdown('<div class="section-title">Your Tatva report</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Scores out of 100% for what this snack does for your body.</div>',
        unsafe_allow_html=True,
    )

    result = st.session_state.analysis

    if st.session_state.nutrients is None or result is None:
        st.markdown("""
        <div class="card">
            <h3 style="margin-top:0;">Nothing to show yet 🌱</h3>
            <p style="color:#7C6C8A;">Scan a label and press <b>Confirm &amp; Score</b>
            in the SCAN tab to see your report.</p>
        </div>
        """, unsafe_allow_html=True)

    else:
        nutrients = st.session_state.nutrients
        scores = result["scores"]
        verdicts = result["verdicts"]
        best = result["best"]

        render_verdict(result)
        render_agent(st.session_state.agent_report)

        # ---- auto-detected profile
        best_line = {
            "muscle_gain": "Its protein and nutrient quality make it most useful for building muscle.",
            "fat_loss": "Its calories, fibre and sugar make it most useful when managing weight.",
            "overall": "It is most useful as a generally balanced snack.",
        }[best]
        if result["profile"] == "Occasional treat":
            best_line = "No goal scored well. Best kept as an occasional treat."

        st.markdown(f"""
        <div class="profile">
            <div class="small-label">TATVA'S READ</div>
            <h2>{result['profile']}</h2>
            <p>{best_line}</p>
        </div>
        """, unsafe_allow_html=True)

        # ---- score rings
        c1, c2, c3 = st.columns(3)
        ring_items = [
            (c1, "💪 Muscle gain", "muscle_gain"),
            (c2, "🔥 Weight / fat loss", "fat_loss"),
            (c3, "🌿 Overall health", "overall"),
        ]
        for col, title, key in ring_items:
            verdict, tone = verdicts[key]
            with col:
                st.markdown(
                    score_ring(title, scores[key], verdict, tone, is_best=(key == best and result["profile"] != "Occasional treat")),
                    unsafe_allow_html=True,
                )

        # ---- ML Nutri-Score prediction
        ml = result.get("ml", {})
        st.markdown("### 🤖 ML Nutri-Score prediction")

        if ml.get("available"):
            grade_colors = {"A": "#2FAE66", "B": "#9ACD32", "C": "#FFC94D", "D": "#FF8A3D", "E": "#FF6B5B"}
            gcol = grade_colors.get(ml["grade"], "#6B7285")

            m1, m2 = st.columns([1, 2])
            with m1:
                st.markdown(f"""
                <div class="card" style="text-align:center;">
                    <div class="small-label">PREDICTED GRADE</div>
                    <div style="width:92px;height:92px;border-radius:50%;background:{gcol};
                                margin:12px auto;display:flex;align-items:center;justify-content:center;
                                font-size:48px;font-weight:800;color:#FFFFFF;">{ml['grade']}</div>
                    <div style="color:#7C6C8A;font-size:13.5px;">
                        Confidence {ml['confidence']:g}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with m2:
                st.markdown('<div class="card"><div class="small-label">GRADE PROBABILITIES</div>', unsafe_allow_html=True)
                for g in ["a", "b", "c", "d", "e"]:
                    p = ml["probabilities"].get(g, 0.0)
                    c = grade_colors[g.upper()]
                    st.markdown(f"""
                    <div style="display:flex;align-items:center;gap:10px;margin:7px 0;">
                        <div style="width:22px;font-weight:800;">{g.upper()}</div>
                        <div style="flex:1;background:#F4E8D8;border-radius:8px;height:14px;overflow:hidden;">
                            <div style="width:{p}%;background:{c};height:100%;"></div>
                        </div>
                        <div style="width:54px;text-align:right;font-size:13px;color:#7C6C8A;">{p:g}%</div>
                    </div>
                    """, unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            st.caption(
                f"The Overall health score blends 50% rule-based ({result['rule_overall']}%) "
                f"and 50% ML-based ({ml['score']}%). The model was trained to predict Open Food Facts "
                "Nutri-Score grades, so it reflects Nutri-Score logic, not muscle-gain or safety."
            )
        else:
            st.info(f"ML grade not available: {ml.get('reason', 'unknown reason')}. "
                    "Scores above use the rule-based method only.")

        # ---- nutrition at a glance
        st.markdown("### Nutrition at a glance")
        metric_items = [
            ("Calories", "calories", "kcal"), ("Protein", "protein", "g"),
            ("Total sugar", "sugar", "g"), ("Fiber", "fiber", "g"),
            ("Total fat", "fat", "g"), ("Added sugar", "added_sugar", "g"),
        ]
        rows = [st.columns(3), st.columns(3)]
        for i, (label, key, unit) in enumerate(metric_items):
            value = nutrients.get(key)
            try:
                display = f"{float(value):g} {unit}" if value is not None else "Not available"
            except (ValueError, TypeError):
                display = "Check label"
            with rows[i // 3][i % 3]:
                st.metric(label, display)

        # ---- good / watch
        g_col, w_col = st.columns(2)
        with g_col:
            st.markdown("#### ✅ What works")
            if result["good"]:
                for line in result["good"]:
                    st.markdown(f"- {line}")
            else:
                st.caption("Nothing stands out as a strength.")
        with w_col:
            st.markdown("#### ⚠️ What to watch")
            if result["watch"]:
                for line in result["watch"]:
                    st.markdown(f"- {line}")
            else:
                st.caption("No major flags on the nutrient values.")

        # ---- health concerns
        st.markdown("---")
        st.markdown("### 🛡️ Health-concern screen")

        concerns = result["concerns"]

        if not concerns["ingredient_scan_done"]:
            st.info(
                "No ingredients list was detected, so this screen only used the nutrient values. "
                "Paste the ingredients in the SCAN tab for a fuller check."
            )

        r1, r2 = st.columns(2)

        def risk_block(col, title, emoji, data, empty_msg):
            with col:
                st.markdown(f"""
                <div class="risk-card risk-{data['level']}">
                    <span class="risk-pill pill-{data['level']}">{data['level'].upper()} CONCERN</span>
                    <h3>{emoji} {title}</h3>
                </div>
                """, unsafe_allow_html=True)
                if data["notes"]:
                    for note in data["notes"]:
                        st.markdown(f"- {note}")
                else:
                    st.markdown(empty_msg)

        risk_block(
            r1, "Cancer-related indicators", "🧬", concerns["cancer"],
            "No recognised cancer-linked ingredients or nutrient patterns found on this label.",
        )
        risk_block(
            r2, "Reproductive-health indicators", "🌸", concerns["reproductive"],
            "No recognised reproductive-health risk indicators found on this label.",
        )

        if concerns["other_ingredients"]:
            st.markdown("#### Other ingredients worth a look")
            for item in concerns["other_ingredients"]:
                st.markdown(f"- **{item['name']}**: {item['why']}")

        st.markdown("""
        <div class="disclaimer">
            <b>Please read:</b> a label cannot tell you whether a snack <i>is</i> cancerous or will harm fertility.
            Tatva only flags ingredients and nutrient levels that bodies like IARC/WHO, EFSA, the FDA and the WCRF
            have linked to higher risk. Risk depends on how much and how often you eat something.
            Scores are an educational estimate, not a medical rating. For health conditions, pregnancy or
            fertility planning, speak to a doctor or registered dietitian.
        </div>
        """, unsafe_allow_html=True)


# ===================================================
# TAB 3: ASK TATVA (chat with the Qwen agent)
# ===================================================

with tab_chat:

    st.markdown('<div class="section-title">Ask Tatva</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Ask follow-up questions about the snack you just scanned. '
        'Answers come only from its report.</div>',
        unsafe_allow_html=True,
    )

    _report = st.session_state.agent_report

    if _report is None:
        st.markdown("""
        <div class="card">
            <h3 style="margin-top:0;">No snack to talk about yet</h3>
            <p style="color:#7C6C8A;">Scan a label and press <b>Confirm &amp; Score</b> with the
            Qwen AI agent switched on (see the AI engine box in the SCAN FOOD tab).</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.caption(f"Verdict being discussed: {_report.headline}")

        for turn in st.session_state.chat:
            with st.chat_message(turn["role"]):
                st.write(turn["content"])

        with st.form("chat_form", clear_on_submit=True):
            question = st.text_input(
                "Your question",
                placeholder="Can I eat this every day? Is it okay after a workout?",
            )
            sent = st.form_submit_button("Ask Tatva", use_container_width=True)

        if sent and question.strip():
            q = question.strip()
            past = list(st.session_state.chat)
            st.session_state.chat.append({"role": "user", "content": q})
            try:
                with st.spinner("Tatva is thinking..."):
                    reply = llm_agent.answer(_report, past, q)
            except llm_agent.LLMError as e:
                reply = f"Sorry, I could not answer that right now. ({e})"
            st.session_state.chat.append({"role": "assistant", "content": reply})
            st.rerun()

        st.markdown(
            '<div class="disclaimer">Tatva explains what is on the label. It is not medical advice. '
            'For health conditions, pregnancy or fertility planning, ask a doctor or dietitian.</div>',
            unsafe_allow_html=True,
        )


# ===================================================
# TAB 4: LABEL GUIDE
# ===================================================

with tab_guide:

    st.markdown('<div class="section-title">How to check a snack yourself</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">A label cannot prove a snack is safe or unsafe, '
        'but these five checks catch most of the real red flags.</div>',
        unsafe_allow_html=True,
    )

    g1, g2 = st.columns(2)

    with g1:
        st.markdown("""
        <div class="card">
            <div class="small-label">STEP 1</div>
            <h4 style="margin:6px 0;">Read the ingredients, not the front</h4>
            <p>Ingredients are listed from most to least. If sugar, refined flour or palm oil
            come first, that is what you are mostly eating. Long lists of additives usually mean ultra-processed food.</p>
        </div>
        <div class="card">
            <div class="small-label">STEP 2</div>
            <h4 style="margin:6px 0;">Look for cancer-linked additives</h4>
            <p>Search the list for: <b>nitrite / nitrate (E249-E252, INS 250)</b> in cured meats,
            <b>potassium bromate (E924)</b>, <b>BHA (E320)</b>, <b>titanium dioxide (E171)</b>,
            <b>caramel colour IV (E150d)</b> and <b>aspartame (E951)</b>.
            IARC lists processed meat as carcinogenic (Group 1) and the others as possibly carcinogenic (2B).</p>
        </div>
        <div class="card">
            <div class="small-label">STEP 3</div>
            <h4 style="margin:6px 0;">Find trans fat</h4>
            <p>Trans fat should be <b>0 g</b>. Even when a label says 0, "partially hydrogenated oil",
            "vanaspati" or "margarine" in the ingredients means some is present. It is linked to heart disease
            and to poorer fertility outcomes.</p>
        </div>
        """, unsafe_allow_html=True)

    with g2:
        st.markdown("""
        <div class="card">
            <div class="small-label">STEP 4</div>
            <h4 style="margin:6px 0;">Check sugar and salt per serving</h4>
            <p><b>Added sugar:</b> under 5 g is low, over 15 g is high (WHO: under about 25 g a day).<br>
            <b>Sodium:</b> under 140 mg is low, over 600 mg is high for one snack.</p>
        </div>
        <div class="card">
            <div class="small-label">STEP 5</div>
            <h4 style="margin:6px 0;">Check the serving size</h4>
            <p>Labels often show values for a tiny serving. If you eat the whole packet,
            multiply every number by the number of servings.</p>
        </div>
        <div class="card soft">
            <div class="small-label">GOOD TO KNOW</div>
            <h4 style="margin:6px 0;">Where a label cannot help</h4>
            <p>Acrylamide (formed when starchy foods are fried or baked at high heat), contaminants from packaging
            such as BPA or phthalates, and pesticide residues are not on the label. For these, choose less
            fried and less processed foods, and avoid heating food in plastic.</p>
        </div>
        """, unsafe_allow_html=True)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="site-footer">
    <div>
        <div class="fb">🥗 Tatva</div>
        <div class="ft">Understand labels. Score snacks. Spot the red flags.<br>
        An educational nutrition-information project, not medical advice.</div>
    </div>
    <div class="src">
        <span>Data: Open Food Facts</span><span>Qwen via Ollama</span><span>WHO</span><span>IARC</span><span>EFSA</span><span>FDA</span>
    </div>
</div>
""", unsafe_allow_html=True)