from pathlib import Path
import sys
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
from data_utils import load_heart_data, split_features_target

st.set_page_config(page_title="HeartCare AI", page_icon="❤️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
:root{--navy:#10243A;--teal:#16B8A6;--ink:#172B3A;--muted:#718391;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;}
.stApp{background:radial-gradient(circle at 8% 0%,rgba(22,184,166,.08),transparent 24rem),linear-gradient(180deg,#F7FAFC,#F1F6F8);color:var(--ink)}
.block-container{max-width:1250px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#10243A,#173653)}
[data-testid="stSidebar"] *{color:#F2F7FA!important}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#C5D5DF!important}
.hero{background:linear-gradient(115deg,#10243A 0%,#173B57 68%,#126B70 130%);border-radius:24px;padding:36px 40px;color:white;position:relative;overflow:hidden;box-shadow:0 16px 40px rgba(16,36,58,.13);margin-bottom:25px}
.hero:after{content:'✚';position:absolute;right:42px;top:-40px;font-size:190px;color:rgba(255,255,255,.045)}
.kicker{color:#73E0D4;font-size:.74rem;font-weight:800;letter-spacing:.16em;text-transform:uppercase;margin-bottom:12px}
.hero h1{color:white;font-family:'Manrope',sans-serif;font-size:clamp(2rem,4vw,3.1rem);line-height:1.1;letter-spacing:-.045em;margin:0 0 12px;font-weight:800}
.hero p{color:#D2E2EA;font-size:1rem;max-width:720px;margin:0;line-height:1.65}
.section-kicker{color:#0D8F83;font-size:.72rem;font-weight:800;letter-spacing:.14em;text-transform:uppercase;margin:4px 0 6px}
.section-title{color:#10243A;font-family:'Manrope',sans-serif;font-size:1.45rem;font-weight:800;letter-spacing:-.025em;margin:0 0 5px}
.section-sub{color:#718391;margin-bottom:18px;font-size:.9rem}
div[data-testid="stVerticalBlockBorderWrapper"]{border:1px solid #E4EDF1;border-radius:18px;background:rgba(255,255,255,.94);box-shadow:0 7px 24px rgba(25,54,73,.045)}
div.stButton>button,div[data-testid="stFormSubmitButton"] button{background:linear-gradient(100deg,#0D9F91,#16B8A6);color:white;border:0;border-radius:12px;min-height:3.1rem;font-weight:800;box-shadow:0 8px 18px rgba(22,184,166,.2)}
div.stButton>button:hover,div[data-testid="stFormSubmitButton"] button:hover{color:white;background:#0B887D}
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div{border-radius:10px;border-color:#DCE7EC;background:#FBFDFE}
label,[data-testid="stWidgetLabel"] p{color:#314B5C!important;font-weight:600!important}
.result-card{border:1px solid #DDEBEA;border-radius:18px;padding:22px 24px;background:linear-gradient(135deg,#fff,#F1FBF9);box-shadow:0 10px 28px rgba(16,65,72,.06)}
.result-kicker{color:#0D8F83;font-size:.72rem;font-weight:800;letter-spacing:.13em;text-transform:uppercase}
.result-number{color:#10243A;font-family:'Manrope',sans-serif;font-size:2.5rem;font-weight:800;letter-spacing:-.05em;margin:4px 0}
.result-note{color:#718391;font-size:.86rem}
.footer-note{border-top:1px solid #E2EAEE;color:#788A96;font-size:.78rem;padding-top:16px;margin-top:30px;line-height:1.6}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = ROOT / "models" / "final_model.pkl"
st.sidebar.markdown("# ❤️ HeartCare AI")
st.sidebar.caption("Machine Learning · Health Analytics")
st.sidebar.divider()
st.sidebar.markdown("### About this tool")
st.sidebar.write("An educational machine-learning demonstration that analyzes health measurements and returns a model prediction.")
st.sidebar.markdown("### How it works")
st.sidebar.markdown("1. Enter the measurements\n2. Run the analysis\n3. Review the model output")
st.sidebar.caption("Dataset: UCI Heart Disease")

st.markdown("""
<div class="hero">
  <div class="kicker">Intelligent Health Analytics</div>
  <h1>Heart Disease<br>Prediction</h1>
  <p>Explore a machine-learning assessment based on health measurements. Enter the available patient data to view the model's prediction.</p>
</div>
<div class="section-kicker">Patient assessment</div>
<div class="section-title">Enter health information</div>
<div class="section-sub">Use the same units and category codes as the UCI dataset.</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python src/run_pipeline.py` from the project folder first.")
    st.stop()
try:
    model = joblib.load(MODEL_PATH)
    df = load_heart_data()
    X, y, numeric, categorical = split_features_target(df)
except Exception as exc:
    st.error(f"Could not load model or dataset: {exc}")
    st.stop()

FIELD_INFO = {
    "age": ("Age", "Years"), "sex": ("Sex", "0 = female, 1 = male"),
    "cp": ("Chest Pain Type", "Dataset category code (0–3)"),
    "trestbps": ("Resting Blood Pressure", "mm Hg"),
    "chol": ("Serum Cholesterol", "mg/dl"),
    "fbs": ("Fasting Blood Sugar", "1 = above 120 mg/dl"),
    "restecg": ("Resting ECG", "Dataset category code"),
    "thalach": ("Maximum Heart Rate", "Beats per minute"),
    "exang": ("Exercise-Induced Angina", "1 = yes, 0 = no"),
    "oldpeak": ("ST Depression", "Relative to rest"),
    "slope": ("ST Slope", "Dataset category code"),
    "ca": ("Major Vessels", "Dataset category code (0–3)"),
    "thal": ("Thalassemia", "Dataset category code"),
}
def label(c): return FIELD_INFO.get(c, (c.replace('_',' ').title(), ''))[0]
def help_text(c): return FIELD_INFO.get(c, ('','Use the value and coding from the dataset.'))[1]

values = {}
with st.form("patient_form"):
    with st.container(border=True):
        st.markdown("#### 01  ·  Personal information")
        cols = st.columns(2)
        personal = [c for c in X.columns if c in ("age", "sex")]
        for i,c in enumerate(personal):
            with cols[i % 2]:
                s = X[c]
                if c in categorical:
                    opts = sorted(s.dropna().unique().tolist())
                    values[c] = st.selectbox(label(c), opts, format_func=lambda v: ("Female" if int(v)==0 else "Male") if c=="sex" else str(v), help=help_text(c), key=f"personal_{c}")
                else:
                    a = pd.to_numeric(s, errors="coerce").dropna()
                    values[c] = st.number_input(label(c), min_value=float(a.min()), max_value=float(a.max()), value=float(a.median()), step=1.0, help=help_text(c), key=f"personal_{c}")
    with st.container(border=True):
        st.markdown("#### 02  ·  Clinical measurements")
        remaining = [c for c in X.columns if c not in values]
        cols = st.columns(2)
        for i,c in enumerate(remaining):
            with cols[i % 2]:
                s = X[c]
                if c in categorical:
                    opts = sorted(s.dropna().unique().tolist())
                    values[c] = st.selectbox(label(c), opts, format_func=lambda v: str(v), help=help_text(c), key=f"clinical_{c}")
                else:
                    a = pd.to_numeric(s, errors="coerce").dropna()
                    step = 0.1 if c == "oldpeak" else 1.0
                    values[c] = st.number_input(label(c), min_value=float(a.min()), max_value=float(a.max()), value=float(a.median()), step=step, help=help_text(c), key=f"clinical_{c}")
    submitted = st.form_submit_button("Analyze patient data  →", use_container_width=True)

if submitted:
    row = pd.DataFrame([{c: values[c] for c in X.columns}], columns=X.columns)
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0, 1])
    st.markdown('<div class="section-kicker">Analysis complete</div><div class="section-title">Prediction overview</div>', unsafe_allow_html=True)
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        st.markdown(f'<div class="result-card"><div class="result-kicker">Estimated model probability</div><div class="result-number">{probability:.1%}</div><div class="result-note">Probability assigned by the classifier to the positive dataset class.</div></div>', unsafe_allow_html=True)
        st.progress(probability, text="Model probability")
    with right:
        if prediction == 1:
            st.error("**Model classification: Positive**\n\nThe model assigned this input to the heart-disease class.")
        else:
            st.success("**Model classification: Negative**\n\nThe model assigned this input to the no-heart-disease class.")
        st.caption("This is a model classification, not a clinical diagnosis or validated individual medical risk.")
    with st.expander("Review submitted measurements"):
        st.dataframe(pd.DataFrame([{"Feature": label(c), "Entered value": values[c], "Unit / coding": help_text(c)} for c in X.columns]), use_container_width=True, hide_index=True)
else:
    st.info("Complete the fields above, then select **Analyze patient data** to view the model output.")

st.markdown("""<div class="footer-note"><strong>Important:</strong> HeartCare AI is an educational machine-learning project. It is not intended for diagnosis, screening, treatment decisions, or emergency use. Predictions may be inaccurate and must not replace assessment by a qualified healthcare professional. The dataset is limited and the model has not been clinically validated.</div>""", unsafe_allow_html=True)
