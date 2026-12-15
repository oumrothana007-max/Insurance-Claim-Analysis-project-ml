"""
Streamlit demo for the Health Insurance Claim Amount project.

Run from the repository root with:
    streamlit run app/app.py

The app loads the saved Pipeline from models/best_model.joblib. It does NOT
retrain the model: imputation, one-hot encoding, scaling and the tuned Gradient
Boosting regressor are all inside that one file. The two engineered features
from the EDA (``bmi_smoker`` and ``is_obese``) are added just before
prediction.
"""
from html import escape
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from streamlit import config as st_config

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"
COMPARISON_PATH = ROOT / "results" / "comparison_table.csv"
MODEL_NAME = "Gradient Boosting"

# Theme colours, set here so that no separate config.toml file is needed.
THEME = {
    "theme.base": "light",
    "theme.primaryColor": "#24466B",
    "theme.backgroundColor": "#F7F9FC",
    "theme.secondaryBackgroundColor": "#FFFFFF",
    "theme.textColor": "#263445",
    "theme.sidebar.backgroundColor": "#12315C",
    "theme.sidebar.secondaryBackgroundColor": "#24487A",
    "theme.sidebar.textColor": "#FFFFFF",
    "theme.sidebar.primaryColor": "#FFD54F",  # sliders: "#FFFFFF" for white
    "theme.sidebar.borderColor": "#3B5E8C",
}

if any(st_config.get_option(key) != value for key, value in THEME.items()):
    for key, value in THEME.items():
        st_config.set_option(key, value)
    st.rerun()  # reload once so the browser receives the colours


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Gradient Boosting model not found: {MODEL_PATH}. "
            "Run the Gradient Boosting notebook and make sure it saves the pipeline "
            "to models/rom_somonea_gradient_boosting.joblib (or rerun 03_comparison.ipynb)."
        )
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    """Read this model's test metrics from the CSV. Missing values stay None."""
    metrics = {"rmse": None, "r2": None, "mae": None}
    try:
        table = pd.read_csv(COMPARISON_PATH)
        table.columns = [str(c).strip().lower() for c in table.columns]
        row = table.loc[table["model"] == MODEL_NAME].iloc[0]
        for key in metrics:
            column = f"test_{key}"
            if column in row.index and pd.notna(row[column]):
                metrics[key] = float(row[column])
    except (OSError, KeyError, IndexError, ValueError):
        pass
    return metrics


st.set_page_config(
    page_title="Health Insurance Claim Estimator",
    page_icon=":material/health_and_safety:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --navy: #24466B; --blue: #54789C; --bg: #F7F9FC; --card: #FFFFFF;
        --text: #263445; --muted: #718096; --line: #E5EAF0;
    }
    .stApp { background: var(--bg); color: var(--text); }
    .stApp, .stApp p, .stApp label, .stApp input, .stApp h1, .stApp h2, .stApp h3 {
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1080px; padding-top: 3.2rem; padding-bottom: 2rem; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #17396A 0%, #0F2A52 100%);
    }
    .side-title { font-size: 1.05rem; font-weight: 600; color: #FFFFFF; }
    .side-help { font-size: 0.8rem; color: #DCE5EF; }
    .side-group {
        font-size: 0.8rem; font-weight: 600; color: #FFFFFF;
        border-bottom: 1px solid rgba(255,255,255,0.18); padding: 0.5rem 0 0.35rem;
    }

    .masthead {
        display: flex; align-items: center; gap: 0.85rem;
        border-bottom: 1px solid var(--line);
        padding-bottom: 1.1rem; margin-bottom: 0.6rem;
    }
    .masthead svg { flex: none; }
    .masthead .title {
        font-size: 1.45rem; font-weight: 700; color: var(--navy);
        letter-spacing: -0.015em; line-height: 1.3;
    }
    .masthead .sub { font-size: 0.9rem; color: var(--muted); }

    .result {
        background: var(--navy); color: #FFFFFF; border-radius: 6px;
        padding: 1.6rem 1.8rem; min-height: 232px;
    }
    .result .label { font-size: 0.9rem; font-weight: 500; color: #C9D6E5; }
    .result .value {
        font-size: 3.4rem; font-weight: 700; line-height: 1.15;
        letter-spacing: -0.03em; font-variant-numeric: tabular-nums;
        margin: 0.25rem 0 0.9rem;
    }
    .result .note {
        font-size: 0.85rem; line-height: 1.55; color: #DCE5EF;
        border-top: 1px solid rgba(255,255,255,0.18); padding-top: 0.85rem;
    }

    .panel {
        background: var(--card); border: 1px solid var(--line);
        border-radius: 6px; padding: 1.1rem 1.3rem; margin-bottom: 0.5rem;
    }
    .metrics { min-height: 232px; }
    .panel-title {
        font-size: 0.95rem; font-weight: 600; color: var(--navy);
        margin-bottom: 0.4rem;
    }
    .row {
        display: flex; justify-content: space-between; gap: 1rem;
        padding: 0.52rem 0; border-top: 1px solid var(--line); font-size: 0.88rem;
    }
    .row span { color: var(--muted); }
    .row b { font-weight: 600; text-align: right; font-variant-numeric: tabular-nums; }
    .small { font-size: 0.78rem; color: var(--muted); line-height: 1.55; margin-top: 0.6rem; }

    .summary {
        display: grid; grid-template-columns: repeat(4, 1fr);
        column-gap: 1.2rem; row-gap: 0.9rem; margin-top: 0.5rem;
    }
    .summary div { border-top: 1px solid var(--line); padding-top: 0.55rem; }
    .summary span { display: block; font-size: 0.76rem; color: var(--muted); }
    .summary b { font-size: 0.95rem; font-weight: 600; }

    .disclaimer {
        font-size: 0.78rem; color: var(--muted); line-height: 1.6;
        border-top: 1px solid var(--line); padding-top: 0.9rem; margin-top: 0.8rem;
    }
    @media (max-width: 640px) {
        .summary { grid-template-columns: repeat(2, 1fr); }
        .result .value { font-size: 2.6rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

model = load_model()
metrics = load_metrics()

# ---------- Applicant inputs ----------
with st.sidebar:
    st.markdown(
        '<div class="side-title">Applicant details</div>'
        '<div class="side-help">The estimate updates as you change values.</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-group">Personal</div>', unsafe_allow_html=True)
    age = st.slider("Age (years)", min_value=18, max_value=64, value=39, step=1)
    gender = st.selectbox("Gender", ["male", "female"], index=0, format_func=str.capitalize)

    st.markdown('<div class="side-group">Health</div>', unsafe_allow_html=True)
    bmi = st.number_input("BMI (kg/m²)", min_value=15.0, max_value=55.0, value=28.5, step=0.1)
    bloodpressure = st.slider("Blood pressure (mmHg)", min_value=80, max_value=140, value=92, step=1)
    diabetic = st.selectbox("Diabetic", ["No", "Yes"], index=0)
    smoker = st.selectbox("Smoker", ["No", "Yes"], index=0)

    st.markdown('<div class="side-group">Household</div>', unsafe_allow_html=True)
    children = st.slider("Number of children", min_value=0, max_value=5, value=1, step=1)
    region = st.selectbox(
        "Region", ["southeast", "southwest", "northeast", "northwest"], index=0,
        format_func=str.capitalize,
    )

# ---------- Prediction ----------
applicant = pd.DataFrame(
    [{
        "age": float(age),
        "gender": gender,
        "bmi": float(bmi),
        "bloodpressure": int(bloodpressure),
        "diabetic": diabetic,
        "children": int(children),
        "smoker": smoker,
        "region": region,
    }]
)

# Engineered features from the EDA. The saved pipeline starts after these, so
# they must be added here before the model is called.
applicant["bmi_smoker"] = applicant["bmi"] * applicant["smoker"].map({"Yes": 1, "No": 0}).fillna(0)
applicant["is_obese"] = (applicant["bmi"] >= 30).astype(int)

prediction = float(model.predict(applicant)[0])

# ---------- Header ----------
st.markdown(
    """
    <div class="masthead">
        <svg width="38" height="38" viewBox="0 0 24 24" fill="none" stroke="#24466B"
             stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M12 3l7.5 2.8v5.7c0 4.6-3.1 8-7.5 9.5-4.4-1.5-7.5-4.9-7.5-9.5V5.8z"/>
            <path d="M12 8.5v6M9 11.5h6"/>
        </svg>
        <div>
            <div class="title">Health Insurance Claim Estimator</div>
            <div class="sub">Estimates an applicant's annual claim amount from demographic and health details.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def money(value):
    return "Not available" if value is None else f"${value:,.0f}"


# ---------- Result and model performance ----------
left, right = st.columns([1.6, 1], gap="medium")

with left:
    st.markdown(
        f"""
        <div class="result">
            <div class="label">Estimated annual claim</div>
            <div class="value">${prediction:,.0f}</div>
            <div class="note">
                The model's estimate of the yearly claim amount for an applicant with this
                profile. It is not a premium and not an approval or rejection decision.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    r2_text = "Not available" if metrics["r2"] is None else f"{metrics['r2']:.3f}"
    rows = [
        ("Model", MODEL_NAME),
        ("Test RMSE", money(metrics["rmse"])),
        ("Test R²", r2_text),
        ("Test MAE", money(metrics["mae"])),
    ]
    st.markdown(
        '<div class="panel metrics"><div class="panel-title">Model performance</div>'
        + "".join(f'<div class="row"><span>{k}</span><b>{v}</b></div>' for k, v in rows)
        + "</div>",
        unsafe_allow_html=True,
    )

# ---------- Applicant summary ----------
summary = [
    ("Age", f"{age} years"),
    ("Gender", gender.capitalize()),
    ("BMI", f"{bmi:.1f} kg/m²"),
    ("Blood pressure", f"{bloodpressure} mmHg"),
    ("Diabetic", diabetic),
    ("Smoker", smoker),
    ("Children", str(children)),
    ("Region", region.capitalize()),
]
st.markdown(
    '<div class="panel"><div class="panel-title">Applicant summary</div><div class="summary">'
    + "".join(f"<div><span>{k}</span><b>{escape(v)}</b></div>" for k, v in summary)
    + "</div></div>",
    unsafe_allow_html=True,
)

# ---------- Details ----------
with st.expander("About the model"):
    st.markdown(
        "- Model: Gradient Boosting Regressor, selected by the team because it achieved "
        "the highest test R² (0.849) and the lowest test RMSE ($4,974.51) on the held-out test set.\n"
        "- Best parameters: learning_rate=0.05, max_depth=2, n_estimators=150, subsample=1.0.\n"
        "- Test performance: RMSE = $4,974.51, MAE = $3,762.33, and R² = 0.849 (CV RMSE = $5,350.00).\n"
        "- The app loads the saved preprocessing-and-model Pipeline; it does not "
        "train or tune the model when a prediction is requested.\n"
        "- Limitation: this is an educational estimate based on the available dataset, "
        "not an official insurance quote or a medical decision."
    )

with st.expander("Record sent to the model"):
    st.dataframe(applicant, hide_index=True)

st.markdown(
    '<div class="disclaimer">Educational model prediction for a Fundamentals of Machine Learning '
    "final project. It is not an official insurance quote or a medical decision. "
    "AI assistance is declared in the README.</div>",
    unsafe_allow_html=True,
)
