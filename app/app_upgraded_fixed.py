import re
import sys
from pathlib import Path
from textwrap import dedent

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATHS AND PAGE CONFIGURATION
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent
if PROJECT_ROOT.name.lower() == "app":
    PROJECT_ROOT = PROJECT_ROOT.parent

MODEL_PATH = PROJECT_ROOT / "models" / "final_svm_model.joblib"
VECTORIZER_PATH = PROJECT_ROOT / "models" / "final_tfidf_vectorizer.joblib"
RESULTS_PATH = PROJECT_ROOT / "results"
SRC_PATH = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="AI Bug Severity Predictor",
    page_icon="\U0001F41E",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SHARED STYLING
# ============================================================
st.markdown(
    """
    <style>
    .stApp { background: #F4F7FC; }
    [data-testid="stSidebar"] { background: #14213D; }
    [data-testid="stSidebar"] * { color: #F8FAFC !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: 7px 4px; }
    .block-container { max-width: 1400px; padding-top: 1.7rem; padding-bottom: 3rem; }
    .hero { background: linear-gradient(120deg,#14213D,#294B78); padding: 27px 30px;
            border-radius: 16px; color: white; margin-bottom: 22px; }
    .hero h1 { color: white; font-size: 30px; margin: 0 0 7px 0; }
    .hero p { color: #DBEAFE; margin: 0; font-size: 15px; }
    .section-title { color: #172554; font-size: 22px; font-weight: 750; margin: 8px 0 12px; }
    .small-note { color: #64748B; font-size: 13px; }
    .result-card { background: white; padding: 22px; border-radius: 14px;
                   border-left: 7px solid var(--accent); box-shadow: 0 3px 15px rgba(0,0,0,.055); }
    .result-label { color: #64748B; font-size: 12px; font-weight: 700; letter-spacing: 1px; }
    .result-value { color: var(--accent); font-size: 29px; font-weight: 850; margin-top: 5px; }
    div[data-testid="stForm"] { background: white; padding: 18px; border-radius: 14px; border: 1px solid #E2E8F0; }
    div.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] button {
        background: #2457A6; color: white; border: 0; border-radius: 8px; min-height: 43px; font-weight: 650;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL LOADING AND ORIGINAL PREDICTION LOGIC
# ============================================================
@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"SVM model not found: {MODEL_PATH}")
    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(f"TF-IDF vectorizer not found: {VECTORIZER_PATH}")
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)


def preprocess_text(text):
    text = str(text).lower().strip()
    return re.sub(r"\s+", " ", text)


def explain_prediction(text_features, model, vectorizer):
    scores = model.decision_function(text_features)[0]
    ranked_indices = scores.argsort()[::-1]
    predicted_index, runner_up_index = ranked_indices[0], ranked_indices[1]
    feature_values = text_features.toarray().ravel()
    coefficient_difference = model.coef_[predicted_index] - model.coef_[runner_up_index]
    contributions = feature_values * coefficient_difference
    feature_names = vectorizer.get_feature_names_out()
    active_indices = feature_values.nonzero()[0]
    supporting_terms, opposing_terms = [], []
    for index in active_indices:
        contribution = float(contributions[index])
        term = feature_names[index]
        if contribution > 0:
            supporting_terms.append((term, contribution))
        elif contribution < 0:
            opposing_terms.append((term, contribution))
    supporting_terms.sort(key=lambda item: item[1], reverse=True)
    opposing_terms.sort(key=lambda item: item[1])
    return {
        "supporting_terms": supporting_terms[:5],
        "opposing_terms": opposing_terms[:5],
        "runner_up": str(model.classes_[runner_up_index]),
        "score_margin": float(scores[predicted_index] - scores[runner_up_index]),
        "bias_difference": float(model.intercept_[predicted_index] - model.intercept_[runner_up_index]),
    }


SEVERITY_COLORS = {
    "blocker": "#DC2626", "critical": "#EA580C", "major": "#CA8A04",
    "minor": "#2563EB", "normal": "#16A34A", "trivial": "#64748B",
}
SEVERITY_ORDER = ["blocker", "critical", "major", "minor", "normal", "trivial"]

try:
    model, tfidf = load_artifacts()
except Exception as exc:
    st.error("Unable to load the trained model files.")
    st.exception(exc)
    st.stop()

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
if "windows_events" not in st.session_state:
    st.session_state.windows_events = []


# ============================================================
# REUSABLE UI HELPERS
# ============================================================
def page_header(title, subtitle):
    st.markdown(
        f"<div class='hero'><h1>{title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


def show_prediction_result(record):
    prediction = record["prediction"]
    accent = SEVERITY_COLORS.get(prediction, "#2457A6")
    st.markdown(
        f"<div class='result-card' style='--accent:{accent}'><div class='result-label'>PREDICTED SEVERITY</div>"
        f"<div class='result-value'>{prediction.upper()}</div></div>",
        unsafe_allow_html=True,
    )
    st.caption("AI-generated estimate. Human review is recommended; this is not a verified developer assessment.")
    with st.expander("Why did the model make this prediction?", expanded=True):
        st.write(f"**Comparison:** {prediction.upper()} versus {record['runner_up'].upper()}")
        left, right = st.columns(2)
        with left:
            st.markdown("**Terms supporting the prediction**")
            if record["supporting_terms"]:
                for term, value in record["supporting_terms"]:
                    st.write(f"+ `{term}` — {value:.4f}")
            else:
                st.write("No positive feature contributions found.")
        with right:
            st.markdown("**Terms favoring the runner-up**")
            if record["opposing_terms"]:
                for term, value in record["opposing_terms"]:
                    st.write(f"`{term}` — {value:.4f}")
            else:
                st.write("No negative feature contributions found.")
        st.metric("Decision score difference", f"{record['score_margin']:.4f}")
        st.caption(f"Constant intercept difference: {record['bias_difference']:+.4f}")
        st.info("These are feature contributions to the difference between two SVM decision scores. They are not probabilities, calibrated confidence, or proof of causation.")


def read_result_csv(filename):
    path = RESULTS_PATH / filename
    if not path.exists():
        return None
    try:
        data = pd.read_csv(path)
        unnamed_columns = [column for column in data.columns if str(column).startswith("Unnamed:")]

        # The confusion-matrix CSV stores actual class labels in its saved index.
        # Keep that information as a normal column, but remove any extra CSV index fields.
        if filename == "grouped_confusion_matrix.csv" and unnamed_columns:
            data = data.rename(columns={unnamed_columns[0]: "Actual"})
            data = data.drop(columns=unnamed_columns[1:], errors="ignore")
        elif unnamed_columns:
            data = data.drop(columns=unnamed_columns, errors="ignore")
        return data
    except Exception as exc:
        st.warning(f"Could not read {filename}: {exc}")
        return None


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    st.markdown("# \U0001F41E Bug Severity AI")
    st.caption("NLP • Machine Learning • Diagnostics")
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Bug Severity Predictor", "Windows Diagnostics", "Model Analytics", "About & Limitations"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Model: Balanced Linear SVM")
    st.caption("Features: TF-IDF (5,000)")
    st.caption("Dataset: 88,682 Bugzilla reports")


# ============================================================
# PAGE 1: DASHBOARD
# ============================================================
if page == "Dashboard":
    page_header("AI-Based Software Bug Severity Predictor", "A machine-learning application for classifying software bug descriptions and exploring diagnostic evidence.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Baseline test accuracy", "78.56%")
    c2.metric("Baseline macro F1", "0.3787")
    c3.metric("Severity categories", "6")
    c4.metric("Bugzilla records", "88,682")
    st.markdown("<div class='section-title'>Application modules</div>", unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            st.subheader("\U0001F9E0 Bug Severity Predictor")
            st.write("Enter a software bug description to obtain an SVM severity estimate and inspect the strongest feature contributions.")
    with b:
        with st.container(border=True):
            st.subheader("\U0001F5A5\uFE0F Windows Diagnostics")
            st.write("Read recent Windows Application error events, inspect experimental SVM outputs, and optionally request a local Ollama explanation.")
    st.warning("The baseline model is strongest on Normal and Critical reports and substantially weaker on several minority classes, especially Major and Minor. Review the class-wise results in Model Analytics.")
    st.caption(f"Predictions in this session: {len(st.session_state.prediction_history)}")


# ============================================================
# PAGE 2: BUG SEVERITY PREDICTOR
# ============================================================
elif page == "Bug Severity Predictor":
    page_header("Bug Severity Predictor", "Classify a Bugzilla-style short description using the saved Linear SVM model.")
    left, right = st.columns([1.6, 1], gap="large")
    with left:
        with st.form("bug_prediction_form"):
            bug_description = st.text_area("Bug Description", placeholder="Example: Application crashes when the user clicks the login button after entering valid credentials.", height=170, max_chars=1000)
            submitted = st.form_submit_button("Predict Bug Severity", type="primary", use_container_width=True)
    with right:
        with st.container(border=True):
            st.markdown("**Model information**")
            st.write("Algorithm: Balanced Linear SVM")
            st.write("Text features: TF-IDF, 5,000 features")
            st.write("Training source: Bugzilla Eclipse bug reports")
            st.write("Training records: 88,682")
            st.write("Classes: Blocker, Critical, Major, Minor, Normal, Trivial")
    if submitted:
        if not bug_description.strip():
            st.warning("Please enter a bug description before predicting.")
        else:
            try:
                with st.spinner("Analyzing bug description..."):
                    cleaned_text = preprocess_text(bug_description)
                    if len(cleaned_text) > 255:
                        st.warning("This description is longer than the 255-character maximum observed in the training dataset. The prediction may be less reliable.")
                    features = tfidf.transform([cleaned_text])
                    prediction = str(model.predict(features)[0])
                    explanation = explain_prediction(features, model, tfidf)
                record = {"description": bug_description, "prediction": prediction, **explanation}
                st.session_state.prediction_history.insert(0, record)
                st.session_state.prediction_history = st.session_state.prediction_history[:10]
                st.success("Prediction completed.")
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
    if st.session_state.prediction_history:
        st.markdown("<div class='section-title'>Latest prediction</div>", unsafe_allow_html=True)
        latest = st.session_state.prediction_history[0]
        show_prediction_result(latest)
        st.markdown("**Analyzed description**")
        st.info(latest["description"])
        st.markdown("<div class='section-title'>Recent predictions</div>", unsafe_allow_html=True)
        for index, item in enumerate(st.session_state.prediction_history, start=1):
            st.write(f"**{index}. {item['prediction'].upper()}** — {item['description'][:180]}")
        if st.button("Clear prediction history"):
            st.session_state.prediction_history = []
            st.rerun()


# ============================================================
# PAGE 3: WINDOWS DIAGNOSTICS
# ============================================================
elif page == "Windows Diagnostics":
    page_header("Windows Diagnostics", "Read-only inspection of recent Windows Application errors with optional experimental model and local-AI analysis.")
    st.warning("Windows-event SVM predictions are experimental: the classifier was trained on Bugzilla short descriptions, not Windows Event Logs. Ollama output is generated by a local language model and must be independently checked.")
    if sys.platform != "win32":
        st.error("Windows Diagnostics is available only when this Streamlit app runs on Windows.")
    else:
        max_events = st.slider("Number of recent Application errors to retrieve", min_value=1, max_value=100, value=20)
        if st.button("Retrieve Windows Application Errors", type="primary"):
            try:
                from src.windows_event_analyzer import get_windows_errors
                with st.spinner("Reading Windows Application error events..."):
                    st.session_state.windows_events = get_windows_errors(max_events=max_events)
                st.success(f"Retrieved {len(st.session_state.windows_events)} event(s).")
            except Exception as exc:
                st.error(f"Could not retrieve Windows events: {exc}")
        events = st.session_state.windows_events
        if events:
            st.markdown(f"<div class='section-title'>Retrieved events ({len(events)})</div>", unsafe_allow_html=True)
            for index, event in enumerate(events):
                event_id = event.get("event_id", "Unknown")
                provider = event.get("provider", "Unknown provider")
                label = f"Event {event_id} • {provider} • {event.get('time', '')}"
                with st.expander(label, expanded=(index == 0)):
                    st.write(f"**Level:** {event.get('level', 'Unknown')}")
                    st.text_area("Event message", value=str(event.get("message", "")), height=120, key=f"event_message_{index}", disabled=True)
                    run_col, ai_col = st.columns(2)
                    with run_col:
                        if st.button("Run experimental SVM prediction", key=f"svm_event_{index}"):
                            try:
                                from src.severity_predictor import predict_event_severity
                                with st.spinner("Applying the existing SVM model..."):
                                    result = predict_event_severity(event)
                                st.session_state[f"event_svm_result_{index}"] = result
                            except Exception as exc:
                                st.error(f"SVM prediction failed: {exc}")
                    with ai_col:
                        if st.button("Request local Ollama diagnosis", key=f"ai_event_{index}"):
                            try:
                                from src.local_ai_diagnosis import diagnose_event_with_local_ai
                                with st.spinner("Waiting for the local Ollama model..."):
                                    result = diagnose_event_with_local_ai(event)
                                st.session_state[f"event_ai_result_{index}"] = result
                            except Exception as exc:
                                st.error(f"Local AI diagnosis failed: {exc}")
                    svm_result = st.session_state.get(f"event_svm_result_{index}")
                    if svm_result:
                        st.markdown("**Experimental SVM output**")
                        st.write(f"Predicted label: **{svm_result['prediction'].upper()}**")
                        st.write(f"Matched TF-IDF features: {svm_result['matched_features']} / {svm_result['vocabulary_size']}")
                        if "runner_up" in svm_result:
                            st.write(f"Runner-up: {svm_result['runner_up']} • Decision-score margin: {svm_result['score_margin']:.4f}")
                        st.warning(svm_result["domain_warning"])
                    ai_result = st.session_state.get(f"event_ai_result_{index}")
                    if ai_result:
                        st.markdown("**Local AI diagnosis**")
                        if ai_result.get("success"):
                            st.caption(f"Source: {ai_result.get('source', 'Local Ollama AI')} • Model: {ai_result.get('model', 'unspecified')}")
                            st.markdown(ai_result["diagnosis"])
                            st.caption("No system changes were performed by this diagnostic function.")
                        else:
                            st.error(ai_result.get("error", "Unknown local AI error."))
        else:
            st.info("No events loaded yet. Select the retrieval button to read recent Application errors.")


# ============================================================
# PAGE 4: MODEL ANALYTICS
# ============================================================
elif page == "Model Analytics":
    page_header("Model Analytics", "Review the saved evaluation results. Metrics from different test partitions are shown separately.")
    st.markdown("<div class='section-title'>Original baseline evaluation</div>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", "78.56%")
    m2.metric("Macro F1", "0.3787")
    m3.metric("Weighted F1", "0.7813")
    st.caption("Original stratified test split: 13,303 reports. These metrics describe the saved baseline model.")
    st.markdown("<div class='section-title'>Original baseline class-wise performance</div>", unsafe_allow_html=True)
    baseline_rows = [
        ["blocker", 0.18, 0.38, 0.24, 119],
        ["critical", 0.65, 0.73, 0.69, 891],
        ["major", 0.21, 0.14, 0.17, 686],
        ["minor", 0.12, 0.08, 0.10, 469],
        ["normal", 0.88, 0.88, 0.88, 10826],
        ["trivial", 0.18, 0.23, 0.20, 312],
    ]
    baseline_df = pd.DataFrame(baseline_rows, columns=["Severity", "Precision", "Recall", "F1", "Support"])
    st.dataframe(baseline_df, use_container_width=True, hide_index=True)
    st.bar_chart(baseline_df.set_index("Severity")[["F1"]])
    st.markdown("<div class='section-title'>Group-aware evaluation</div>", unsafe_allow_html=True)
    g1, g2, g3 = st.columns(3)
    g1.metric("Accuracy", "79.41%")
    g2.metric("Macro F1", "0.3855")
    g3.metric("Weighted F1", "0.7876")
    st.caption("Separate group-aware test partition: 13,276 reports, with cleaned-description groups kept disjoint across train, validation and test. These are not directly paired with the original split metrics.")
    grouped_rows = [
        ["blocker", 0.19, 0.42, 0.26, 115],
        ["critical", 0.67, 0.71, 0.69, 866],
        ["major", 0.20, 0.14, 0.17, 654],
        ["minor", 0.16, 0.08, 0.11, 487],
        ["normal", 0.88, 0.89, 0.89, 10852],
        ["trivial", 0.18, 0.22, 0.20, 302],
    ]
    grouped_df = pd.DataFrame(grouped_rows, columns=["Severity", "Precision", "Recall", "F1", "Support"])
    st.dataframe(grouped_df, use_container_width=True, hide_index=True)
    st.bar_chart(grouped_df.set_index("Severity")[["F1"]])
    grouped_cm = read_result_csv("grouped_confusion_matrix.csv")
    if grouped_cm is not None:
        st.markdown("**Group-aware confusion matrix**")
        st.dataframe(grouped_cm, use_container_width=True, hide_index=True)
    else:
        st.caption("Group-aware confusion-matrix CSV was not found at the expected results path.")
    tuning = read_result_csv("grouped_svm_validation_tuning.csv")
    if tuning is not None:
        st.markdown("**Validation C-value comparison**")
        st.dataframe(tuning, use_container_width=True, hide_index=True)
    st.info("Exploratory comparisons found that square-root class weighting raised accuracy but reduced macro F1 and Major/Minor recall. C=0.05 was selected by validation macro F1, but its test macro F1 (0.3846) did not exceed the C=0.1 group-aware reference (0.3855). The saved original SVM remains in use.")


# ============================================================
# PAGE 5: ABOUT AND LIMITATIONS
# ============================================================
elif page == "About & Limitations":
    page_header("About the Project", "Scope, methodology, evaluation caveats and responsible-use guidance.")
    st.subheader("Project methodology")
    st.write("The project uses Bugzilla Eclipse bug-report short descriptions as text input and the recorded severity label as the target. Text is lowercased, whitespace-normalized and represented with TF-IDF features (up to 5,000 features, unigrams and bigrams). The saved classifier is a class-balanced Linear SVM.")
    st.subheader("Severity categories")
    st.write(", ".join(label.title() for label in SEVERITY_ORDER))
    st.subheader("Known limitations")
    st.markdown("""
    - Performance is uneven across the six severity classes; the Normal class dominates the dataset.
    - The baseline macro F1 is 0.3787, so accuracy alone does not describe minority-class performance.
    - Major and Minor recall are low in the reported evaluations.
    - The model was trained on short Bugzilla descriptions, not full reports or Windows Event Logs.
    - Windows-event SVM predictions are out-of-domain experiments and should not be treated as verified severity labels.
    - SVM decision-score margins are not calibrated probabilities or confidence percentages.
    - Local language-model explanations can contain errors and require independent verification.
    - This application does not automatically repair Windows or change system settings.
    """)
    st.subheader("Technology stack")
    st.write("Python • Streamlit • scikit-learn • TF-IDF • LinearSVC • joblib • Windows Event Log • Ollama (optional local AI)")


# ============================================================
# FOOTER
# ============================================================
st.divider()
st.markdown(
    "<div style='text-align:center;color:#64748B;font-size:12px;padding-top:8px;'>"
    "AI-Based Software Bug Severity Predictor • NLP + Machine Learning • Human review required"
    "</div>",
    unsafe_allow_html=True,
)
