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


# --------------------------------------------------------------------------- header
st.title("🛡️ Geek.ai — Phishing URL Detector")
st.caption("Scores a link **before the click**, using only the shape of its domain name. "
           "CET433 Selected Topics in Cyber · Elsewedy University of Technology")

with st.sidebar:
    st.header("Decision policy")
    st.markdown(
        f"- **SAFE**: P(phishing) < **{TH['warn']:.2f}**\n"
        f"- **SUSPICIOUS** (warn): {TH['warn']:.2f} – {TH['block']:.2f}\n"
        f"- **PHISHING** (block): ≥ **{TH['block']:.2f}**")
    st.caption("Thresholds are chosen from the business cost of mistakes: the block level lets through "
               "at most ~1% of legitimate links, the warn level at most ~10%.")
    st.header("Model")
    st.markdown("Tuned **XGBoost** on 12 hostname features plus the top-level domain. "
                "Trained on PhiUSIIL (2024) and legitimate hosts from popular domains.")
    st.header("Limits")
    st.caption("The model sees only the hostname. It cannot detect phishing pages hosted on hacked "
               "legitimate sites or on ordinary-looking .com domains. Use it alongside other controls.")

tab_one, tab_many = st.tabs(["Check a URL", "Check many URLs"])

# --------------------------------------------------------------------------- single URL
with tab_one:
    if "url" not in st.session_state:
        st.session_state.url = EXAMPLES["Real bank"]

    st.write("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, (label, ex_url) in zip(cols, EXAMPLES.items()):
        if col.button(label, use_container_width=True):
            st.session_state.url = ex_url

    url = st.text_input("URL to check", key="url", placeholder="https://example.com/login")
    host = get_host(url)

    if not host:
        st.info("Enter a URL or a domain name.")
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
        m1.metric("P(phishing)", f"{p:.1%}")
        m2.metric("Warn at", f"{TH['warn']:.0%}")
        m3.metric("Block at", f"{TH['block']:.0%}")
        st.progress(min(max(p, 0.0), 1.0))

        e = explainer.explain(X)[0]
        left, right = st.columns([1, 1.25])
        with left:
            st.subheader("Why?")
            for r in explainer.reasons(e, top=4):
                st.markdown(f"- {r}")
            feats = pd.DataFrame({
                "feature": [READABLE.get(n, n) for n in e.feature_names],
                "value": [str(v) for v in e.display_data],
                "SHAP (→ phishing if > 0)": np.round(e.values, 3),
            }).sort_values("SHAP (→ phishing if > 0)", key=np.abs, ascending=False)
            st.dataframe(feats, hide_index=True, use_container_width=True)
        with right:
            st.subheader("Contribution of each feature")
            fig = plt.figure()
            shap.plots.waterfall(e, max_display=10, show=False)
            st.pyplot(plt.gcf(), clear_figure=True)
            st.caption("Starts from the model's average output and adds each feature's push "
                       "(log-odds). Red pushes towards phishing, blue towards safe.")

# --------------------------------------------------------------------------- batch
with tab_many:
    text = st.text_area("One URL per line", height=180,
                        value="\n".join(EXAMPLES.values()))
    urls = [u.strip() for u in text.splitlines() if u.strip()]
    if urls:
        X, proba = score(urls)
        out = pd.DataFrame({"url": urls, "host": [get_host(u) for u in urls],
                            "P(phishing)": np.round(proba, 3),
                            "decision": [decide(p) for p in proba]})
        counts = out["decision"].value_counts()
        c1, c2, c3 = st.columns(3)
        c1.metric("SAFE", int(counts.get("SAFE", 0)))
        c2.metric("SUSPICIOUS", int(counts.get("SUSPICIOUS", 0)))
        c3.metric("PHISHING", int(counts.get("PHISHING", 0)))
        st.dataframe(out, hide_index=True, use_container_width=True)
        st.download_button("Download results (CSV)", out.to_csv(index=False).encode("utf-8"),
                           "geekai_results.csv", "text/csv")
