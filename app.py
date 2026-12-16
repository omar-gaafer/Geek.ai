"""
Geek.ai — Phishing URL Detector (Streamlit demo)

Run locally:   streamlit run app.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from explain import READABLE, HostExplainer  # noqa: E402
from feature_extractor import extract_features, get_host  # noqa: E402

st.set_page_config(page_title="Geek.ai — Phishing URL Detector", page_icon="🛡️", layout="wide")

# Presentation-only styling: Egyptian street-comic palette and hand-drawn accents.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800;900&display=swap');
:root { --ink:#17202a; --paper:#fff9e9; --red:#e84b36; --teal:#167c80; --yellow:#f4c542; }
html, body, [class*="css"] { font-family:'Cairo', sans-serif; }
.stApp { background-color:#f6efdc; background-image:radial-gradient(#d9cda9 0.7px, transparent 0.7px); background-size:14px 14px; }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1180px; padding-top:2rem; }
h1 { color:var(--ink); font-weight:900 !important; letter-spacing:-1px; }
h2,h3 { color:var(--ink); font-weight:800 !important; }
[data-testid="stSidebar"] { background:#183b3c; }
[data-testid="stSidebar"] * { color:#fff9e9 !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { line-height:1.8; }
[data-testid="stTabs"] button { font-family:'Cairo',sans-serif; font-weight:800; }
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea { border:2px solid #17202a; border-radius:12px; background:#fffdf7; }
[data-testid="stMetric"] { background:#fff9e9; border:2px solid #17202a; border-radius:14px; padding:12px 16px; box-shadow:4px 4px 0 #17202a; }
.stButton button { border:2px solid #17202a; border-radius:12px; background:#f4c542; color:#17202a; font-weight:800; box-shadow:3px 3px 0 #17202a; transition:transform .12s; }
.stButton button:hover { color:#17202a; border-color:#17202a; transform:translateY(-2px); }
[data-testid="stDataFrame"] { border:2px solid #17202a; border-radius:12px; overflow:hidden; }
.egypt-hero { display:flex; align-items:center; gap:22px; background:#fff9e9; border:3px solid #17202a; border-radius:20px; padding:20px 24px; margin:8px 0 18px; box-shadow:7px 7px 0 #17202a; }
.egypt-hero .sticker { flex:0 0 auto; font-size:3.1rem; transform:rotate(-8deg); }
.egypt-hero .bubble { background:#f4c542; border:2px solid #17202a; border-radius:18px 18px 18px 4px; padding:10px 16px; font-weight:800; color:#17202a; }
.egypt-hero p { margin:3px 0; color:#39444b; }
.comic-note { background:#dff1e8; border:2px dashed #167c80; padding:10px 14px; border-radius:12px; font-weight:700; }
@media (max-width:700px) { .egypt-hero { gap:10px; padding:14px; } .egypt-hero .sticker { font-size:2.2rem; } }
</style>
""", unsafe_allow_html=True)

VERDICT_STYLE = {
    "SAFE":       ("#1E7B4F", "#E7F6EE", "✅", "No phishing signs in this domain name."),
    "SUSPICIOUS": ("#9A6200", "#FFF4DC", "⚠️", "Some phishing signs. Show the user a warning before opening."),
    "PHISHING":   ("#B42318", "#FDECEA", "⛔", "Strong phishing signs. Block this link."),
}
EXAMPLES = {
    "Real bank": "https://www.cibeg.com/en/personal",
    "Bank login subdomain": "https://online.cibeg.com/",
    "Look-alike on cheap TLD": "http://cib-egypt-secure-login.xyz/verify",
    "Free hosting": "https://paypal-account-verify.pages.dev/",
    "Plain-looking .com": "https://dorainsurance.com/",
}


@st.cache_resource
def load_model():
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    thresholds = json.loads((ROOT / "models" / "thresholds.json").read_text())
    return model, HostExplainer(model), thresholds


model, explainer, TH = load_model()


def decide(p: float) -> str:
    if p >= TH["block"]:
        return "PHISHING"
    if p >= TH["warn"]:
        return "SUSPICIOUS"
    return "SAFE"


def score(urls):
    X = pd.DataFrame([extract_features(u) for u in urls])
    return X, model.predict_proba(X)[:, 1]


# --------------------------------------------------------------------------- video and header (visual only)
st.video(
    str(ROOT / "اعلان البنك الأهلي المصري - ما تقوم تطمن على فلوسك - رمضان 2014.mp4"),
    autoplay=True,
    muted=True,
    width="stretch",
)
st.title("🛡️ Geek.ai | كاشف اللينكات")
st.markdown("""
<div class="egypt-hero" dir="rtl">
  <div class="sticker">🕵️‍♂️</div>
  <div>
    <div class="bubble">استنى يا نجم… اللينك ده مضمون؟</div>
    <p>نكشف شكل الدومين قبل ما تدوس — عشان مايبقاش يومك مش معدّي على خير 😅</p>
  </div>
  <div style="margin-right:auto;font-size:2.5rem;transform:rotate(8deg)">🔗</div>
</div>
<div class="comic-note" dir="rtl">📣 خليك صاحي: اللينك اللي مستعجلّك غالبًا مستني منك دوسة!</div>
""", unsafe_allow_html=True)
st.caption("CET433 Selected Topics in Cybersecurity · Elsewedy University of Technology")

with st.sidebar:
    st.header("📌 على جنب كده")
    st.header("🚦 قواعد الحكم")
    st.markdown(
        f"- **SAFE**: P(phishing) < **{TH['warn']:.2f}**\n"
        f"- **SUSPICIOUS** (warn): {TH['warn']:.2f} – {TH['block']:.2f}\n"
        f"- **PHISHING** (block): ≥ **{TH['block']:.2f}**")
    st.caption("Thresholds are chosen from the business cost of mistakes: the block level lets through "
               "at most ~1% of legitimate links, the warn level at most ~10%.")
    st.header("🧠 الموديل")
    st.markdown("Tuned **XGBoost** on 12 hostname features plus the top-level domain. "
                "Trained on PhiUSIIL (2024) and legitimate hosts from popular domains.")
    st.header("⚠️ خد بالك")
    st.caption("The model sees only the hostname. It cannot detect phishing pages hosted on hacked "
               "legitimate sites or on ordinary-looking .com domains. Use it alongside other controls.")

tab_one, tab_many = st.tabs(["🔎 لينك واحد", "📋 كذا لينك مرة واحدة"])

# --------------------------------------------------------------------------- single URL
with tab_one:
    if "url" not in st.session_state:
        st.session_state.url = EXAMPLES["Real bank"]

    st.write("جرّب مثال يا معلم:")
    cols = st.columns(len(EXAMPLES))
    for col, (label, ex_url) in zip(cols, EXAMPLES.items()):
        if col.button(label, use_container_width=True):
            st.session_state.url = ex_url

    url = st.text_input("حط اللينك هنا", key="url", placeholder="https://example.com/login")
    host = get_host(url)

    if not host:
        st.info("اكتب لينك أو اسم دومين الأول.")
    else:
        X, proba = score([url])
        p = float(proba[0])
        verdict = decide(p)
        fg, bg, icon, msg = VERDICT_STYLE[verdict]

        st.markdown(
            f"""<div style="border-left:6px solid {fg};background:{bg};padding:16px 20px;border-radius:8px;margin:8px 0 16px">
            <div style="font-size:1.6rem;font-weight:700;color:{fg}">{icon} {verdict}</div>
            <div style="color:#333;margin-top:4px">{msg}</div>
            <div style="color:#555;margin-top:8px;font-size:0.9rem">Analysed host: <code>{host}</code></div>
            </div>""", unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("نسبة الاشتباه في اللينك", f"{p:.1%}", help="تقدير الموديل لمدى احتمال أن يكون الدومين مخصصًا للتصيّد.")
        m2.metric("يظهر تحذير عند", f"{TH['warn']:.0%}", help="لو نسبة الاشتباه وصلت للرقم ده، النتيجة تبقى مشبوهة.")
        m3.metric("يُمنع عند", f"{TH['block']:.0%}", help="لو نسبة الاشتباه وصلت للرقم ده، النتيجة تبقى تصيّد.")
        st.progress(min(max(p, 0.0), 1.0))

        e = explainer.explain(X)[0]
        left, right = st.columns([1, 1.25])
        with left:
            st.subheader("إيه اللي خلّاه يشك؟")
            for r in explainer.reasons(e, top=4):
                st.markdown(f"- {r}")
            feats = pd.DataFrame({
                "feature": [READABLE.get(n, n) for n in e.feature_names],
                "value": [str(v) for v in e.display_data],
                "SHAP (→ phishing if > 0)": np.round(e.values, 3),
            }).sort_values("SHAP (→ phishing if > 0)", key=np.abs, ascending=False)
            st.dataframe(feats, hide_index=True, use_container_width=True)
        with right:
            st.subheader("كل علامة مأثرة قد إيه")
            fig = plt.figure()
            shap.plots.waterfall(e, max_display=10, show=False)
            st.pyplot(plt.gcf(), clear_figure=True)
            st.caption("Starts from the model's average output and adds each feature's push "
                       "(log-odds). Red pushes towards phishing, blue towards safe.")

# --------------------------------------------------------------------------- batch
with tab_many:
    text = st.text_area("كل لينك في سطر لوحده", height=180,
                        value="\n".join(EXAMPLES.values()))
    urls = [u.strip() for u in text.splitlines() if u.strip()]
    if urls:
        X, proba = score(urls)
        out = pd.DataFrame({"url": urls, "host": [get_host(u) for u in urls],
                            "P(phishing)": np.round(proba, 3),
                            "decision": [decide(p) for p in proba]})
        counts = out["decision"].value_counts()
        c1, c2, c3 = st.columns(3)
        c1.metric("تمام ✅", int(counts.get("SAFE", 0)))
        c2.metric("مش مريح ⚠️", int(counts.get("SUSPICIOUS", 0)))
        c3.metric("نصب غالبًا ⛔", int(counts.get("PHISHING", 0)))
        st.dataframe(out, hide_index=True, use_container_width=True)
        st.download_button("نزّل النتايج (CSV)", out.to_csv(index=False).encode("utf-8"),
                           "geekai_results.csv", "text/csv")
