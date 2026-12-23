"""TruthLens polished Streamlit UI — presentation only, original GNB + SPRT unchanged.
Copy to E:\\TruthLens-Model\\scripts\\app_truthlens_premium.py
Run: python -m streamlit run scripts\\app_truthlens_premium.py
"""
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_truthlens import transform, sprt  # Reuse original feature pipeline and SPRT unchanged.

MODEL_PATH = ROOT / "truthlens_text.pkl"
METRICS_PATH = ROOT / "metrics.json"

st.set_page_config(
    page_title="TruthLens · News Intelligence",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp { background: radial-gradient(ellipse at 78% 0%, rgba(25,72,94,.16), transparent 38%), #0b111b; }
.block-container { max-width: 1180px; padding-top: 2.3rem; padding-bottom: 4rem; }
section[data-testid="stSidebar"] { background: #0e1725; border-right: 1px solid #233245; }
section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }
.hero { border: 1px solid #30465a; border-radius: 22px; padding: 28px 34px; margin-bottom: 24px;
  background: linear-gradient(112deg, #142d42, #102a32 64%, #14221e); box-shadow: 0 15px 50px rgba(0,0,0,.13); }
.eyebrow { text-transform: uppercase; letter-spacing: .16em; color: #7ad4d2; font-size: .78rem; font-weight: 750; }
.hero h1 { color: #f3f7fb; margin: .18em 0 .15em; font-size: clamp(2rem, 3vw, 2.7rem); letter-spacing: -.04em; }
.hero p { color: #bed0df; font-size: 1.03rem; margin-bottom: 0; }
.panel { background: #121e2e; border: 1px solid #2a3a51; padding: 21px 24px; border-radius: 16px; margin-bottom: 14px; }
.panel-title { font-size: 1.1rem; font-weight: 750; color: #eff6fd; margin-bottom: .45rem; }
.muted { color: #a8bcd0; font-size: .94rem; }
.pill { display:inline-block; padding:.33rem .72rem; border:1px solid #3c5366; border-radius:99px; color:#b9d6e1; font-size:.78rem; font-weight:650; margin-right:7px; }
.result { border-radius: 18px; padding: 25px 28px; border: 1px solid #365064; margin: 12px 0 18px; background: #142437; }
.result-real { background:linear-gradient(110deg,#102e2c,#122333); border-color:#28746c; }
.result-fake { background:linear-gradient(110deg,#38232b,#182636); border-color:#9b5264; }
.result-uncertain { background:linear-gradient(110deg,#392f1b,#192637); border-color:#8f7443; }
.result .kicker { color:#b6c9d9; font-size:.86rem; letter-spacing:.08em; text-transform:uppercase; font-weight:750; }
.result .verdict { font-size:2rem; font-weight:800; margin: .25rem 0; color:#f4f8fc; }
.result .description { color:#cad8e5; font-size:.92rem; }
.step { background:#132234; border:1px solid #304256; border-radius:14px; padding:18px 18px; min-height:130px; }
.step-num { font-size:.82rem; font-weight:750; color:#76c8cb; }
.step-title { font-weight:800; margin:5px 0; color:#f2f7fa; }
.step-text { color:#b5c6d6; font-size:.86rem; }
[data-testid="stMetric"] { background:#142133; border:1px solid #2d4057; padding:18px 20px; border-radius:16px; }
[data-testid="stMetricLabel"] { color:#b4cad9; }
[data-testid="stMetricValue"] { color:#eef6fb; }
.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] button { border-radius:12px; min-height:3rem; font-weight:750; }
[data-testid="stTextArea"] textarea { background:#111d2d !important; border:1px solid #3a4e63; border-radius:13px; }
hr { border-color: #2a3b51; }
@media(max-width: 800px) { .hero{padding:22px} .block-container{padding-top:1rem} }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading trained TruthLens model…")
def model_bundle(path, modified):
    # Use only your locally generated trusted model .pkl (joblib/pickle can execute code).
    return joblib.load(path)

@st.cache_data(show_spinner=False)
def model_metrics(path, modified):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def hero(eyebrow, title, subtitle):
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def verdict_card(title, value, description, css):
    st.markdown(
        f'<div class="result {css}"><div class="kicker">{title}</div>'
        f'<div class="verdict">{value}</div><div class="description">{description}</div></div>',
        unsafe_allow_html=True,
    )

with st.sidebar:
    st.markdown("## 🔎 TruthLens")
    st.caption("AI-assisted news classification")
    st.divider()
    page = st.radio(
        "Workspace",
        ["🔎 Analyze news", "📊 Model evaluation", "🧠 How it works"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**MODEL ENGINE**")
    st.caption("Gaussian Naive Bayes + Sequential SPRT")
    st.markdown("**INPUT**")
    st.caption("One English headline or short social media post")
    st.markdown("**BENCHMARK**")
    st.caption("WELFake · title-only training")
    st.divider()
    st.caption("Research prototype. Predictions are not verified facts; do not use as the sole basis for important decisions.")

if not MODEL_PATH.is_file():
    st.error("The model is missing: `models/truthlens_text.pkl`.")
    st.code(r"python -u scripts\train_truthlens.py", language="bat")
    st.stop()

try:
    bundle = model_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    needed = {"tfidf", "svd", "gnb", "feature_order"}
    if not isinstance(bundle, dict) or not needed.issubset(bundle):
        st.error("Saved model has missing components. Please restore the original truthlens_text.pkl.")
        st.stop()
except Exception as error:
    st.error(f"Could not load the original saved model: {error}")
    st.stop()

if page.startswith("🔎"):
    hero("NEWS INTELLIGENCE · TEXT ONLY", "TruthLens", "Paste a headline. Get a model assessment — no evidence or external links required.")
    st.markdown("<span class='pill'>Gaussian Naive Bayes</span><span class='pill'>Sequential SPRT</span><span class='pill'>English text</span>", unsafe_allow_html=True)
    st.write("")
    st.subheader("Analyze a news claim")
    with st.form("analysis_form", clear_on_submit=False):
        text = st.text_area(
            "News headline or social-media post",
            height=155,
            placeholder="Paste a news headline or social-media claim here…",
            help="The model was trained on English headlines, not full article bodies.",
        )
        submitted = st.form_submit_button("🔎 Analyze news", type="primary", use_container_width=True)

    if submitted:
        news = text.strip()
        if len(news.split()) < 5:
            st.warning("Please enter an English claim of at least five words.")
            st.session_state.pop("truthlens_premium_result", None)
        elif len(news) > 10000:
            st.warning("Please keep the input under 10,000 characters.")
            st.session_state.pop("truthlens_premium_result", None)
        else:
            with st.spinner("Applying the saved feature pipeline, GNB and SPRT…"):
                X = transform([news], bundle["tfidf"], bundle["svd"])
                gnb = bundle["gnb"]
                pred = int(gnb.predict(X)[0])

                st.write("DEBUG - Raw prediction:", pred)
                st.write("DEBUG - Model classes:", gnb.classes_)
                st.write("DEBUG - Label mapping:", {0: "Fake", 1: "Real"})
                st.write("DEBUG - Raw probabilities:", gnb.predict_proba(X)[0])

                scores = {int(k): float(v) for k, v in zip(gnb.classes_, gnb.predict_proba(X)[0])}
                sp, steps, llr = sprt(X, gnb, bundle["feature_order"])
                sprt_value = int(sp[0])
                gnb_result = "Real" if pred == 1 else "Fake"
                sprt_result = "Uncertain" if sprt_value == -1 else ("Real" if sprt_value == 1 else "Fake")
                st.session_state["truthlens_premium_result"] = {
                    "news": news, "gnb": gnb_result, "sprt": sprt_result,
                    "real": float(scores.get(1, 0)), "fake": float(scores.get(0, 0)),
                    "steps": int(steps[0]), "features": int(X.shape[1]),
                    "llr": float(llr[0]),
                }

    result = st.session_state.get("truthlens_premium_result")
    if result:
        st.divider()
        st.subheader("Analysis result")
        # SPRT decision is shown first when conclusive; if not, don't imply GNB is verified.
        if result["sprt"] == "Uncertain":
            verdict_card("Overall status", "Inconclusive", "SPRT did not reach a decision. The GNB prediction below is advisory only.", "result-uncertain")
        elif result["sprt"] != result["gnb"]:
            verdict_card("Overall status", "Models disagree", "GNB and SPRT reached different results. Review this claim independently.", "result-uncertain")
        else:
            verdict_card("Both models agree", f'{result["gnb"]} · model assessment', "Agreement is not independent fact verification.", "result-real" if result["gnb"] == "Real" else "result-fake")
        c1, c2, c3 = st.columns(3)
        c1.metric("GNB prediction", result["gnb"])
        c2.metric("SPRT decision", result["sprt"])
        c3.metric("Features evaluated", f'{result["steps"]} / {result["features"]}')
        st.write("")
        st.markdown("#### GNB model scores")
        st.caption("These are uncalibrated model outputs — NOT verified probabilities of truth.")
        left, right = st.columns(2)
        with left:
            st.markdown(f'**Real · {result["real"]:.1%}**')
            st.progress(float(np.clip(result["real"], 0, 1)))
        with right:
            st.markdown(f'**Fake · {result["fake"]:.1%}**')
            st.progress(float(np.clip(result["fake"], 0, 1)))
        with st.expander("🔬 Technical details · SPRT evidence accumulation"):
            upper = np.log((1 - .05) / .02)
            lower = np.log(.05 / (1 - .02))
            st.write(f'**Log-Likelihood Ratio (Fake / Real):** {result["llr"]:.3f}')
            st.write(f'**SPRT boundaries:** Real at ≤ {lower:.3f} · Fake at ≥ {upper:.3f}')
            st.write(f'**Features used:** {result["steps"]} / {result["features"]}')
            st.caption("Original α=0.02, β=0.05 theoretical boundaries; empirical error rates may differ.")
        st.info("TruthLens does not verify external sources or detect the truth of breaking events. Treat predictions as research-only signals.")

elif page.startswith("📊"):
    hero("MODEL PERFORMANCE", "Evaluation dashboard", "Reported WELFake benchmark performance — not live fact-checking accuracy.")
    if not METRICS_PATH.exists():
        st.warning("Missing `results/welfake/metrics.json`.")
        st.stop()
    try:
        met = model_metrics(str(METRICS_PATH), METRICS_PATH.stat().st_mtime)
        gnb = met["test_gnb"]
        seq = met["test_sprt"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.error(f"Metrics could not be loaded: {exc}")
        st.stop()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("GNB accuracy", f'{float(gnb["accuracy"]):.2%}')
    c2.metric("GNB macro F1", f'{float(gnb["macro_f1"]):.2%}')
    c3.metric("SPRT coverage", f'{float(seq["coverage"]):.2%}')
    v = seq.get("decided_accuracy")
    c4.metric("SPRT decided accuracy", f'{float(v):.2%}' if v is not None else "N/A")
    st.write("")
    a, b = st.columns([1.05, .95], gap="large")
    with a:
        st.markdown("### Benchmark comparison")
        values = pd.DataFrame({"Accuracy (%)": [100*float(met.get("majority_accuracy", 0)), 100*float(gnb["accuracy"])]}, index=["Majority class", "TruthLens GNB"])
        st.bar_chart(values, horizontal=True, height=220)
        st.caption("Majority-class predictor always selects the more frequent label.")
    with b:
        st.markdown("### Dataset split")
        st.metric("Training headlines", f'{int(met.get("train_rows", 0)):,}')
        st.metric("Validation headlines", f'{int(met.get("valid_rows", 0)):,}')
        st.metric("Test headlines", f'{int(met.get("test_rows", 0)):,}')
    st.divider()
    st.markdown("### Confusion matrix · GaussianNB")
    st.caption("Test labels and predictions from the original saved experiment. Rows = actual labels, columns = predictions.")
    # The original training script prints the confusion matrix but does not store it in metrics.json.
    # These values are transcribed from the exact original TEST GNB console output supplied for this run.
    original_run = (int(met.get("test_rows", 0)) == 9254 and abs(float(gnb["accuracy"]) - 0.8675) < 0.0001)
    if original_run:
        matrix = pd.DataFrame([[4785, 360], [866, 3243]], index=["Actual Fake", "Actual Real"], columns=["Predicted Fake", "Predicted Real"])
        st.dataframe(matrix, use_container_width=True)
        c_fake, c_real = st.columns(2)
        c_fake.metric("Fake recall", f"{4785/(4785+360):.2%}")
        c_real.metric("Real recall", f"{3243/(866+3243):.2%}")
    else:
        st.info("Confusion matrix unavailable in this metrics file; no matrix will be inferred from summary scores.")
    st.warning("SPRT accuracy is measured only on cases where it issued a decision. WELFake is a merged-source, in-dataset benchmark; performance on unseen publishers or current social posts may be substantially lower. This test set has already been reviewed during development.")

else:
    hero("EXPLAINABLE METHODOLOGY", "How TruthLens works", "One user input. Gaussian evidence estimates. Sequential decision making.")
    st.subheader("The classification pipeline")
    cols = st.columns(5, gap="small")
    steps = [
        ("01", "User input", "English headline or short post"),
        ("02", "Text features", "TF-IDF, SVD and numeric statistics"),
        ("03", "GaussianNB", "Gaussian class likelihoods"),
        ("04", "SPRT", "Sequential log-LR thresholds"),
        ("05", "Results", "GNB + SPRT / Uncertain"),
    ]
    for column, (number, title, detail) in zip(cols, steps):
        with column:
            st.markdown(f'<div class="step"><div class="step-num">STEP {number}</div><div class="step-title">{title}</div><div class="step-text">{detail}</div></div>', unsafe_allow_html=True)
    st.write("")
    st.markdown("### The mathematical model")
    st.markdown("**1. Gaussian Naive Bayes · probability distribution per feature**")
    st.latex(r"p(x_i\mid C)=\frac{1}{\sqrt{2\pi\sigma_{C,i}^{2}}}\exp\left(-\frac{(x_i-\mu_{C,i})^2}{2\sigma_{C,i}^2}\right)")
    st.markdown("**2. Naive Bayes · posterior class scores**")
    st.latex(r"P(C\mid\mathbf{x})\propto P(C)\prod_{i=1}^{d}p(x_i\mid C)")
    st.markdown("**3. SPRT · cumulative evidence for Fake versus Real**")
    st.latex(r"S_n=\sum_{i=1}^{n}\log\frac{p(x_i\mid\mathrm{Fake})}{p(x_i\mid\mathrm{Real})}")
    st.markdown("**4. SPRT stopping boundaries · original research settings**")
    st.latex(r"\log A=\log\frac{1-\beta}{\alpha}\approx3.861\qquad\log B=\log\frac{\beta}{1-\alpha}\approx-2.976")
    st.caption("α = 0.02 · β = 0.05. Above log A → Fake; below log B → Real; otherwise continue or return Uncertain if no threshold is crossed.")
    st.divider()
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("### What the app does")
        st.write("It transforms one English headline into numeric features and reports the saved GNB prediction and independent sequential SPRT result.")
        st.write("The SPRT result can be **Uncertain** even if GNB predicts Real or Fake.")
    with right:
        st.markdown("### Important limitations")
        st.write("No web retrieval, citation checking or verification of new events. Source/style patterns and domain shift can affect predictions.")
        st.write("Model scores are not calibrated truth probabilities. The theoretical SPRT bounds do not ensure matching empirical error rates.")
    st.markdown("**Dataset reference:** [WELFake · Zenodo](https://zenodo.org/records/4561253) · **Saved model:** `models/truthlens_text.pkl`")
