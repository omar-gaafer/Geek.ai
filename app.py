"""
Geek.ai — Phishing URL Detector (Streamlit demo)

Run locally:   streamlit run app.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from explain import HostExplainer  # noqa: E402
from feature_extractor import extract_features, get_host  # noqa: E402

st.set_page_config(page_title="Geek.ai — Phishing URL Detector", page_icon="🛡️", layout="wide")

# Presentation-only styling: Egyptian street-comic palette and hand-drawn accents.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800;900&display=swap');
:root { --ink:#17202a; --paper:#fff9e9; --red:#e84b36; --teal:#167c80; --yellow:#f4c542; }
html, body, [class*="css"] { font-family:'Cairo', sans-serif; }
.stApp { background-color:#f6efdc; background-image:radial-gradient(#d9cda9 0.7px, transparent 0.7px); background-size:14px 14px; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background-color:transparent; color:#17202a; direction:rtl; }
[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1500px; width:calc(100% - 3rem); padding-top:2rem; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h3 { color:#17202a !important; font-weight:900 !important; text-align:right; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h1 { font-size:clamp(1.6rem, 2.6vw, 2.25rem) !important; line-height:1.3 !important; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"],
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stWidgetLabel"] p { color:#17202a !important; direction:rtl; text-align:right; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] { direction:rtl; text-align:right; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] li { direction:rtl; text-align:right; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] h3 { direction:rtl; }
[data-testid="stSidebar"] { background:#183b3c; }
[data-testid="stSidebar"] { direction:rtl; }
[data-testid="stSidebar"] * { color:#fff9e9 !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { line-height:1.8; direction:rtl; text-align:right; }
[data-testid="stTabs"] [role="tablist"] { direction:rtl; }
[data-testid="stTabs"] button { direction:rtl; font-family:'Cairo',sans-serif; font-weight:800; }
[data-testid="stMain"] [data-testid="stCaptionContainer"] { direction:rtl; text-align:right; }
.project-caption { direction:ltr; text-align:left; color:#58625f; font-size:.85rem; margin-top:.5rem; }
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea { border:2px solid #17202a; border-radius:12px; background:#fffdf7; color:#17202a !important; }
[data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea { direction:ltr; text-align:left; }
[data-testid="stMetric"] { background:#fff9e9; border:2px solid #17202a; border-radius:14px; padding:12px 16px; box-shadow:4px 4px 0 #17202a; }
[data-testid="stMetricLabel"] { color:#17202a !important; direction:rtl; text-align:right; }
[data-testid="stMetricValue"] { color:#17202a !important; direction:ltr; text-align:center; }
.stButton button { direction:rtl; border:2px solid #17202a; border-radius:12px; background:#f4c542; color:#17202a; font-weight:800; box-shadow:3px 3px 0 #17202a; transition:transform .12s; }
.stButton button:hover { color:#17202a; border-color:#17202a; transform:translateY(-2px); }
[data-testid="stDataFrame"] { border:2px solid #17202a; border-radius:12px; overflow:hidden; }
.egypt-hero { display:flex; align-items:center; gap:22px; direction:rtl; text-align:right; background:#fff9e9; border:3px solid #17202a; border-radius:20px; padding:20px 24px; margin:8px 0 18px; box-shadow:7px 7px 0 #17202a; color:#17202a !important; min-width:0; }
.egypt-hero .sticker { flex:0 0 auto; font-size:3.1rem; transform:rotate(-8deg); }
.egypt-hero > div:nth-child(2) { flex:1 1 auto; min-width:0; }
.egypt-hero .bubble { display:inline-block; max-width:100%; white-space:normal; overflow-wrap:anywhere; line-height:1.5; background:#f4c542; border:2px solid #17202a; border-radius:18px 18px 18px 4px; padding:10px 16px; font-size:clamp(1rem, 1.5vw, 1.3rem); font-weight:800; color:#17202a; }
.egypt-hero p { direction:rtl; text-align:right; margin:3px 0; color:#39444b !important; }
.comic-note { direction:rtl; unicode-bidi:plaintext; text-align:right; background:#dff1e8; border:2px dashed #167c80; padding:10px 14px; border-radius:12px; font-weight:800; line-height:1.8; color:#17202a !important; }
.comic-note * { color:#17202a !important; }
@media (max-width:900px) { .block-container { width:calc(100% - 2rem); } .egypt-hero { gap:12px; padding:16px; } .egypt-hero .sticker { font-size:2.4rem; } }
@media (max-width:600px) { .egypt-hero { gap:9px; padding:12px; } .egypt-hero .sticker { font-size:1.9rem; } .egypt-hero .link-sticker { display:none; } }
</style>
""", unsafe_allow_html=True)

VERDICT_STYLE = {
    "SAFE":       ("#1E7B4F", "#E7F6EE", "✅", "الدومين شكله طبيعي حسب العلامات اللي فحصناها."),
    "SUSPICIOUS": ("#9A6200", "#FFF4DC", "⚠️", "فيه علامات مريبة؛ خليك حذر قبل ما تفتح اللينك."),
    "PHISHING":   ("#B42318", "#FDECEA", "⛔", "علامات قوية على التصيّد؛ الأفضل ما تفتحش اللينك."),
}
EXAMPLES = {
    "بنك رسمي": "https://www.cibeg.com/en/personal",
    "دخول فرعي": "https://online.cibeg.com/",
    "شبيه بنك": "http://cib-egypt-secure-login.xyz/verify",
    "استضافة مجانية": "https://paypal-account-verify.pages.dev/",
    "دومين .com عادي": "https://dorainsurance.com/",
}

FEATURE_AR = {
    "host_length": "طول اسم الدومين", "num_labels": "عدد أجزاء الدومين",
    "num_hyphens": "عدد الشرطات", "num_digits": "عدد الأرقام",
    "digit_ratio": "نسبة الأرقام", "vowel_ratio": "نسبة حروف العلة",
    "entropy": "مدى عشوائية الاسم", "longest_label": "أطول جزء في الدومين",
    "is_ip": "استخدام عنوان IP بدل اسم الموقع", "has_punycode": "ترميز أحرف دولية قد تشبه نطاقًا آخر",
    "num_sensitive_words": "كلمات مثل دخول أو تأكيد", "is_free_hosting": "استضافة مجانية",
    "tld": "امتداد الموقع",
}
VERDICT_AR = {"SAFE": "آمن غالبًا", "SUSPICIOUS": "مريب", "PHISHING": "تصيّد غالبًا"}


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


def impact_text(value: float) -> str:
    if value > 0:
        return "بتزوّد الشك"
    if value < 0:
        return "بتقلّل الشك"
    return "تأثيرها ضعيف جدًا"


# --------------------------------------------------------------------------- video and header (visual only)
st.video(
    str(ROOT / "اعلان البنك الأهلي المصري - ما تقوم تطمن على فلوسك - رمضان 2014.mp4"),
    autoplay=True,
    muted=True,
    loop=True,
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
  <div class="link-sticker" style="margin-right:auto;font-size:2.5rem;transform:rotate(8deg)">🔗</div>
</div>
<div class="comic-note" dir="rtl"><span dir="rtl">خليك صاحي: اللينك اللي مستعجلّك غالبًا مستني منك دوسة!</span> <span aria-hidden="true">📣</span></div>
""", unsafe_allow_html=True)
st.markdown('<div class="project-caption" dir="ltr">CET433 Selected Topics in Cybersecurity · Elsewedy University of Technology</div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("📌 على جنب كده")
    st.header("🚦 النتيجة معناها إيه؟")
    st.markdown(f"""
    <div dir="rtl" style="display:grid;gap:6px;text-align:right">
      <div>✅ آمن غالبًا: أقل من <bdi dir="ltr">{TH['warn']:.0%}</bdi></div>
      <div>⚠️ مريب: من <bdi dir="ltr">{TH['warn']:.0%}</bdi> لأقل من <bdi dir="ltr">{TH['block']:.0%}</bdi></div>
      <div>⛔ تصيّد غالبًا: <bdi dir="ltr">{TH['block']:.0%}</bdi> أو أكتر</div>
    </div>""", unsafe_allow_html=True)
    st.caption("دي حدود تنبيه للموديل، مش حظر تلقائي. ممكن أي فحص يغلط، فراجع اللينك قبل ما تفتحه.")
    st.header("🧠 الموديل")
    st.markdown("الموديل اسمه **XGBoost** وبيحلّل 12 علامة من اسم الدومين وامتداده. اتدرّب على بيانات تصيّد **PhiUSIIL (2024)** ومواقع شرعية شائعة.")
    st.header("⚠️ خد بالك")
    st.caption("الفحص بيبص على اسم الدومين بس؛ مش محتوى الصفحة. ممكن يفوّت صفحة نصب على موقع شرعي مخترق أو دومين شكله عادي. استخدم النتيجة كإشارة وخليك متأكد من عنوان الموقع.")

tab_one, tab_many = st.tabs(["🔎 لينك واحد", "📋 كذا لينك مرة واحدة"])

# --------------------------------------------------------------------------- single URL
with tab_one:
    if "url" not in st.session_state:
        st.session_state.url = EXAMPLES["بنك رسمي"]

    st.write("جرّب مثال يا معلم:")
    examples = list(EXAMPLES.items())
    for start in range(0, len(examples), 2):
        row = examples[start:start + 2]
        cols = st.columns(3) if len(row) == 1 else st.columns(2)
        targets = cols[1:2] if len(row) == 1 else cols
        for col, (label, ex_url) in zip(targets, row):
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
            <div dir="rtl" style="font-size:1.6rem;font-weight:800;color:{fg}">{icon} {VERDICT_AR[verdict]}</div>
            <div style="color:#333;margin-top:4px">{msg}</div>
            <div dir="rtl" style="color:#39444b;margin-top:8px;font-size:0.9rem">الدومين اللي اتفحص: <code dir="ltr">{host}</code></div>
            </div>""", unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("درجة الاشتباه في اللينك", f"{p:.1%}", help="تقدير الموديل لمدى وجود علامات تصيّد في اسم الدومين.")
        m2.metric("نبدأ التحذير عند", f"{TH['warn']:.0%}", help="عند النسبة دي يصنّف الموديل اللينك مريبًا. التطبيق لا يحظر الرابط تلقائيًا.")
        m3.metric("نعتبره تصيّد عند", f"{TH['block']:.0%}", help="عند النسبة دي يصنّف الموديل اللينك تصيّدًا. راجع النتيجة قبل اتخاذ قرار.")
        st.progress(min(max(p, 0.0), 1.0))

        e = explainer.explain(X)[0]
        left, right = st.columns([1, 1])
        strongest = np.argsort(-np.abs(e.values))
        with left:
            st.subheader("إيه اللي خلّاه يشك؟")
            for i in strongest[:4]:
                name = e.feature_names[i]
                shown = e.display_data[i]
                if name == "tld":
                    shown = f".{shown}"
                st.markdown(f"- **{FEATURE_AR.get(name, name)}** ({shown}): {impact_text(e.values[i])}")
        with right:
            st.subheader("كل علامة مأثرة قد إيه")
            raises = [FEATURE_AR.get(e.feature_names[i], e.feature_names[i]) for i in strongest if e.values[i] > 0]
            lowers = [FEATURE_AR.get(e.feature_names[i], e.feature_names[i]) for i in strongest if e.values[i] < 0]
            neutral = [FEATURE_AR.get(e.feature_names[i], e.feature_names[i]) for i in strongest if e.values[i] == 0]
            st.markdown("**علامات زوّدت الشك:** " + ("، ".join(raises) if raises else "مفيش علامات واضحة زوّدته."))
            st.markdown("**علامات قلّلت الشك:** " + ("، ".join(lowers) if lowers else "مفيش علامات واضحة قلّلته."))
            if neutral:
                st.markdown("**تأثيرها ضعيف جدًا:** " + "، ".join(neutral))
            st.caption("الموديل بيجمع تأثير العلامات دي عشان يقدّر درجة الاشتباه. كل علامة لوحدها مش حكم نهائي.")

# --------------------------------------------------------------------------- batch
with tab_many:
    text = st.text_area("كل لينك في سطر لوحده", height=180,
                        value="\n".join(EXAMPLES.values()))
    urls = [u.strip() for u in text.splitlines() if u.strip()]
    if urls:
        X, proba = score(urls)
        out = pd.DataFrame({"الرابط": urls, "الدومين": [get_host(u) for u in urls],
                            "درجة الاشتباه (%)": np.round(proba * 100, 1),
                            "النتيجة": [VERDICT_AR[decide(p)] for p in proba]})
        counts = pd.Series([decide(p) for p in proba]).value_counts()
        c1, c2, c3 = st.columns(3)
        c1.metric("تمام ✅", int(counts.get("SAFE", 0)))
        c2.metric("مريب ⚠️", int(counts.get("SUSPICIOUS", 0)))
        c3.metric("تصيّد غالبًا ⛔", int(counts.get("PHISHING", 0)))
        st.dataframe(out, hide_index=True, use_container_width=True)
        st.download_button("نزّل النتايج (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                           "نتايج_فحص_الروابط.csv", "text/csv")
