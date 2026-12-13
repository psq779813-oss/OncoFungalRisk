from __future__ import annotations

import hashlib
import html
import json
import os
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, os.cpu_count() or 1)))
warnings.filterwarnings(
    "ignore",
    message="Could not find the number of physical cores.*",
    category=UserWarning,
)

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
ASSET_DIR = APP_DIR / "assets"
MODEL_FILENAME = "final_RF_Neural_Network_Bagging_model.joblib"
DEFAULT_MODEL_PATH = APP_DIR / MODEL_FILENAME
LEGACY_MODEL_PATH = APP_DIR / "model" / MODEL_FILENAME
MODEL_CACHE_PATH = Path(tempfile.gettempdir()) / "oncofungalrisk" / MODEL_FILENAME
EXPECTED_MODEL_SHA256 = "f79a3cca21bf957d204e07b684f26a1d18f55cc08d41888b8db3f90a1eeefa21"

TARGET = "Occurrence of fungal infection"
TREE_MODELS = {"RF", "HistGradientBoosting"}
MODEL_METRICS_PATH = DATA_DIR / "three_cohort_performance.csv"
REFERENCE_PATH = DATA_DIR / "reference_profile.json"


st.set_page_config(
    page_title="OncoFungalRisk: Oncology Fungal Infection Risk Prediction Model",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_style() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {padding-top: 1.45rem; padding-bottom: 2.2rem;}
        .page-subtitle {color: #68717d; font-size: 1.0rem; margin-top: -0.55rem; margin-bottom: 1.3rem;}
        .risk-card {padding: 1.05rem 1.2rem; border-radius: 0.9rem; border: 1px solid #e6e6e6;
                    background: #ffffff; box-shadow: 0 1px 8px rgba(0,0,0,0.04);}
        .probability-label {color: #3d4149; font-size: 1.02rem; margin-top: 0.35rem; margin-bottom: 0.25rem;}
        .probability-value {font-size: 2.75rem; font-weight: 680; color: #2f3440; line-height: 1.05;
                            margin-top: 0.25rem; margin-bottom: 1rem;}
        .risk-banner {padding: 0.9rem 1rem; border-radius: 0.6rem; font-size: 1.12rem;
                      font-weight: 650; margin: 0.7rem 0 1.2rem 0;}
        .risk-low {background: #eaf6ec; color: #2e7d32;}
        .risk-intermediate {background: #fff8dc; color: #866b00;}
        .risk-high {background: #fdeaea; color: #b3261e;}
        .about-card {padding: 0.95rem 1rem; border-radius: 0.7rem; background: #e8f1fc;
                     color: #2f618e; line-height: 1.55; margin-bottom: 1rem;}
        .warning-card {padding: 0.9rem 1rem; border-radius: 0.7rem; background: #fff4e5;
                       color: #7a4d00; line-height: 1.55; margin-bottom: 1rem;}
        .guidance-heading {font-size: 1.32rem; font-weight: 700; margin-top: 0.9rem; margin-bottom: 0.7rem;}
        .guidance-risk {font-size: 1.02rem; font-weight: 650; margin-bottom: 0.45rem;}
        .guidance-content {font-size: 0.97rem; line-height: 1.45;}
        .guidance-content h4 {font-size: 1rem; margin: 0.6rem 0 0.15rem 0;}
        .guidance-content ul {margin: 0.08rem 0 0.4rem 1.3rem; padding-left: 0.75rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_reference() -> dict:
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))


def secret_or_env(name: str, default: str = "") -> str:
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    if value is None:
        value = os.environ.get(name, default)
    return str(value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_release_model(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    headers = {"Accept": "application/octet-stream", "User-Agent": "OncoFungalRisk-Streamlit"}
    token = secret_or_env("MODEL_DOWNLOAD_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with requests.get(url, headers=headers, stream=True, timeout=(30, 600)) as response:
        response.raise_for_status()
        with temporary.open("wb") as stream:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    stream.write(chunk)
    temporary.replace(destination)


@st.cache_resource(show_spinner=False)
def load_model_bundle() -> dict:
    configured_path = secret_or_env("FUNGAL_MODEL_PATH")
    candidates = [
        Path(configured_path).expanduser() if configured_path else None,
        DEFAULT_MODEL_PATH,
        LEGACY_MODEL_PATH,
        MODEL_CACHE_PATH,
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            actual_sha256 = sha256_file(candidate)
            if actual_sha256 != EXPECTED_MODEL_SHA256:
                raise ValueError(
                    f"Model SHA-256 validation failed for {candidate}. "
                    f"Expected {EXPECTED_MODEL_SHA256}; received {actual_sha256}."
                )
            return joblib.load(candidate)

    model_url = secret_or_env("MODEL_URL")
    if not model_url:
        raise FileNotFoundError(
            "No local model was found and MODEL_URL is not configured. "
            "Set the GitHub Release asset URL in Streamlit Secrets."
        )
    download_release_model(model_url, MODEL_CACHE_PATH)
    actual_sha256 = sha256_file(MODEL_CACHE_PATH)
    if actual_sha256 != EXPECTED_MODEL_SHA256:
        MODEL_CACHE_PATH.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded model SHA-256 validation failed. "
            f"Expected {EXPECTED_MODEL_SHA256}; received {actual_sha256}."
        )
    return joblib.load(MODEL_CACHE_PATH)


@st.cache_data(show_spinner=False)
def load_metric_table() -> pd.DataFrame:
    table = pd.read_csv(MODEL_METRICS_PATH)
    return table[table["Metric_set"] == "Locked training OOF-F1 threshold"].copy()


def yes_no_label(value: int | float) -> str:
    return "Yes" if int(value) == 1 else "No"


def risk_level(probability: float, medium_cutoff: float, high_cutoff: float) -> str:
    if probability > high_cutoff:
        return "High risk"
    if probability >= medium_cutoff:
        return "Medium risk"
    return "Low risk"


def risk_presentation(probability: float, medium_cutoff: float, high_cutoff: float) -> tuple[str, str, str]:
    if probability > high_cutoff:
        return "High Risk", "risk-high", "🔴"
    if probability >= medium_cutoff:
        return "Medium Risk", "risk-intermediate", "🟡"
    return "Low Risk", "risk-low", "🟢"


def validate_and_prepare_input(input_df: pd.DataFrame, bundle: dict, reference: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = list(bundle["features"])
    missing = sorted(set(features) - set(input_df.columns))
    if missing:
        raise ValueError(f"Missing required variables: {', '.join(missing)}")
    raw = input_df[features].copy()
    for column in features:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")
    defaults = reference["defaults"]
    for column in features:
        if raw[column].isna().any():
            raw[column] = raw[column].fillna(float(defaults[column]))
    raw = raw.reset_index(drop=True)
    numeric = raw.apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    return raw, numeric


def predict_bundle(input_df: pd.DataFrame) -> pd.DataFrame:
    bundle = load_model_bundle()
    reference = load_reference()
    features = list(bundle["features"])
    raw, numeric = validate_and_prepare_input(input_df, bundle, reference)
    component_probabilities = {}
    for model_name in bundle["base_models"]:
        if model_name not in bundle["models"]:
            raise ValueError(f"Base model is missing from the bundle: {model_name}")
        model_input = numeric[features] if model_name in TREE_MODELS else raw[features]
        probabilities = [model.predict_proba(model_input)[:, 1] for model in bundle["models"][model_name]]
        component_probabilities[model_name] = np.mean(np.vstack(probabilities), axis=0)
    output = pd.DataFrame(component_probabilities)
    output["Final_Bagging"] = output[list(bundle["base_models"])].mean(axis=1)
    medium_cutoff = float(reference["medium_risk_cutoff"])
    high_cutoff = float(reference["high_risk_cutoff"])
    output["Risk_Level"] = output["Final_Bagging"].apply(
        lambda value: risk_level(value, medium_cutoff, high_cutoff)
    )
    output["Medium_Risk_Cutoff"] = medium_cutoff
    output["High_Risk_Cutoff"] = high_cutoff
    return output


def approximate_local_contributions(patient: pd.DataFrame) -> pd.DataFrame:
    reference = load_reference()
    bundle = load_model_bundle()
    defaults = reference["defaults"]
    base_probability = float(predict_bundle(patient)["Final_Bagging"].iloc[0])
    rows = []
    for feature in bundle["features"]:
        altered = patient.copy()
        altered.loc[altered.index[0], feature] = defaults[feature]
        altered_probability = float(predict_bundle(altered)["Final_Bagging"].iloc[0])
        rows.append(
            {
                "Feature": feature,
                "Current value": patient.iloc[0][feature],
                "Reference value": defaults[feature],
                "Approximate contribution": base_probability - altered_probability,
            }
        )
    table = pd.DataFrame(rows)
    table["Absolute contribution"] = table["Approximate contribution"].abs()
    return table.sort_values("Absolute contribution", ascending=False).reset_index(drop=True)


def clinical_guidance(
    probability: float,
    medium_cutoff: float,
    high_cutoff: float,
) -> list[tuple[str, list[str]]]:
    if probability > high_cutoff:
        return [
            (
                "High risk: prompt clinical review is recommended",
                [
                    "Conduct fungal culture and consider galactomannan (GM) and 1,3-beta-D-glucan (G test) testing when clinically appropriate.",
                    "Assess immune status, underlying disease, recent antimicrobial exposure, and other modifiable risk factors.",
                    "Consider initiating empirical antifungal therapy after clinical and microbiological review; choice, dose, and duration should follow local guidelines and specialist advice.",
                    "Arrange timely consultation with infectious disease, hematology, critical care, or other relevant teams when invasive fungal infection is suspected.",
                ],
            ),
            (
                "Monitoring and antimicrobial stewardship",
                [
                    "Monitor infection indicators and organ function closely during hospitalization.",
                    "Review the necessity of central venous and urinary catheters and remove avoidable devices.",
                    "Reassess the antibacterial treatment plan and obtain imaging or microbiological studies when clinically indicated.",
                ],
            ),
        ]
    if probability >= medium_cutoff:
        return [
            (
                "Medium risk: further investigation and enhanced surveillance",
                [
                    "Consider additional fungal-related laboratory tests, including GM or G test when appropriate.",
                    "Assess immune status, underlying diseases, and other host-related risk factors.",
                    "Recheck infection indicators regularly and escalate to imaging or culture if symptoms progress.",
                    "Review the rationality of the current antibacterial regimen and the necessity of indwelling catheters.",
                ],
            ),
            (
                "Preventive measures",
                [
                    "Strengthen infection surveillance and document new symptoms, laboratory abnormalities, and invasive procedures.",
                    "Reassess the patient and rerun the prediction if their clinical condition changes.",
                ],
            ),
        ]
    return [
        (
            "Low risk: routine management and monitoring",
            [
                "Continue the current treatment plan and routine infection monitoring.",
                "Monitor changes in infection-related laboratory indicators and clinical symptoms.",
                "Use antibacterial drugs rationally, avoid unnecessary catheters, and strengthen basic care.",
                "If symptoms worsen or new invasive procedures are required, reassess the risk promptly.",
            ],
        )
    ]


def pdf_download_or_embed(path: Path, height: int = 720) -> None:
    if not path.exists():
        st.info(f"Figure file not found: {path.name}")
        return
    data = path.read_bytes()
    st.download_button(
        label=f"Download {path.name}",
        data=data,
        file_name=path.name,
        mime="application/pdf",
        width="stretch",
    )
    image_path = path.with_suffix(".png")
    if image_path.exists():
        st.image(str(image_path), width="stretch")
    else:
        st.info("The image preview is unavailable. Use the button above to download the PDF.")


def single_patient_form() -> pd.DataFrame | None:
    reference = load_reference()
    defaults = reference["defaults"]
    limits = reference["input_limits"]
    st.subheader("Enter the 9 patient variables")
    with st.form("single_patient_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("#### Hospitalization and invasive exposure")
            hospital_days = st.number_input(
                "Length of hospital stay before fungal infection (days)",
                min_value=float(limits["Length of hospital stay before FI (days)"][0]),
                max_value=float(limits["Length of hospital stay before FI (days)"][1]),
                value=float(defaults["Length of hospital stay before FI (days)"]),
                step=1.0,
            )
            central_hours = st.number_input(
                "Duration of central venous catheterization (hours)",
                min_value=0.0,
                max_value=float(limits["Duration of central venous catheterization (hours)"][1]),
                value=float(defaults["Duration of central venous catheterization (hours)"]),
                step=1.0,
            )
            urinary_hours = st.number_input(
                "Duration of urinary catheterization (hours)",
                min_value=0.0,
                max_value=float(limits["Duration of urinary catheterization (hours)"][1]),
                value=float(defaults["Duration of urinary catheterization (hours)"]),
                step=1.0,
            )
        with col2:
            st.markdown("#### Antimicrobial exposure and laboratory findings")
            antibiotic_days = st.number_input(
                "Duration of antibiotic exposure (days)",
                min_value=0.0,
                max_value=float(limits["Duration of antibiotic exposure (days)"][1]),
                value=float(defaults["Duration of antibiotic exposure (days)"]),
                step=1.0,
            )
            surgery_hours = st.number_input(
                "Duration of surgery (hours)",
                min_value=0.0,
                max_value=float(limits["Duration of surgery (hours)"][1]),
                value=float(defaults["Duration of surgery (hours)"]),
                step=0.5,
            )
            wbc = st.number_input(
                "White blood cell count (×10⁹/L)",
                min_value=0.0,
                max_value=float(limits["WBC"][1]),
                value=float(defaults["WBC"]),
                step=0.1,
            )
        with col3:
            st.markdown("#### Infection status and cancer classification")
            fever = st.selectbox(
                "Fever",
                options=[0, 1],
                index=int(defaults["Fever"]),
                format_func=yes_no_label,
            )
            bacterial_infection = st.selectbox(
                "Occurrence of bacterial infection",
                options=[0, 1],
                index=int(defaults["Occurrence of bacterial infection"]),
                format_func=yes_no_label,
            )
            cancer_type = st.selectbox(
                "Detailed cancer type code",
                options=reference["detailed_cancer_type_options"],
                index=reference["detailed_cancer_type_options"].index(
                    int(defaults["Detailed cancer type"])
                ),
                help="Use the standard classification code from the modeling dataset (range 1–11).",
            )
            st.markdown("")
            submitted = st.form_submit_button("Predict fungal infection risk", width="stretch")
    if not submitted:
        return None
    return pd.DataFrame(
        [
            {
                "Length of hospital stay before FI (days)": hospital_days,
                "Duration of central venous catheterization (hours)": central_hours,
                "Duration of antibiotic exposure (days)": antibiotic_days,
                "Duration of urinary catheterization (hours)": urinary_hours,
                "Duration of surgery (hours)": surgery_hours,
                "Fever": fever,
                "Occurrence of bacterial infection": bacterial_infection,
                "WBC": wbc,
                "Detailed cancer type": cancer_type,
            }
        ]
    )


def page_single_patient() -> None:
    patient = single_patient_form()
    if patient is None:
        st.info(
            "Enter the variables and select “Predict fungal infection risk.” "
            "Predictions are for research-based risk stratification and do not replace clinical diagnosis."
        )
        return
    reference = load_reference()
    medium_cutoff = float(reference["medium_risk_cutoff"])
    high_cutoff = float(reference["high_risk_cutoff"])
    with st.spinner("Calculating the four base-model probabilities and Bootstrap Bagging probability..."):
        prediction = predict_bundle(patient)
    probability = float(prediction["Final_Bagging"].iloc[0])
    risk_text, css_class, risk_ball = risk_presentation(probability, medium_cutoff, high_cutoff)

    st.markdown("---")
    st.markdown("### Prediction result")
    st.markdown(
        "<div class='probability-label'>Predicted probability of fungal infection</div>",
        unsafe_allow_html=True,
    )
    st.progress(float(np.clip(probability, 0.0, 1.0)))
    st.markdown(f"<div class='probability-value'>{probability:.1%}</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='risk-banner {css_class}'>{risk_ball} {risk_text}</div>",
        unsafe_allow_html=True,
    )

    component_columns = st.columns(len(reference["base_models"]))
    for column, model_name in zip(component_columns, reference["base_models"]):
        column.metric(model_name, f"{float(prediction[model_name].iloc[0]):.1%}")
    st.caption(
        f"Risk categories: low risk <{medium_cutoff:.0%}; medium risk "
        f"{medium_cutoff:.0%}–{high_cutoff:.0%}; high risk >{high_cutoff:.0%}."
    )

    guidance = clinical_guidance(probability, medium_cutoff, high_cutoff)
    st.markdown("<div class='guidance-heading'>Clinical recommendations</div>", unsafe_allow_html=True)
    for heading, items in guidance:
        st.markdown(f"<div class='guidance-risk'>{html.escape(heading)}</div>", unsafe_allow_html=True)
        with st.container():
            for item in items:
                st.markdown(f"- {item}")
    st.caption(
        "Recommendations are adapted from the referenced fungal infection prediction system and must be "
        "interpreted together with clinical findings, microbiology, local guidelines, and specialist judgment."
    )

    with st.expander("View approximate local feature contributions", expanded=True):
        with st.spinner("Comparing current values with training reference values..."):
            contributions = approximate_local_contributions(patient)
        chart_data = contributions.set_index("Feature")["Approximate contribution"]
        st.bar_chart(chart_data, horizontal=True)
        display = contributions.copy()
        display["Approximate contribution"] = display["Approximate contribution"].map(
            lambda value: f"{value:+.4f}"
        )
        display["Absolute contribution"] = display["Absolute contribution"].map(
            lambda value: f"{value:.4f}"
        )
        st.dataframe(
            display[["Feature", "Current value", "Reference value", "Approximate contribution"]],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Local contributions are model-agnostic approximations. Each feature is replaced with its "
            "training reference value to estimate the resulting change in the final Bagging probability. "
            "A positive value indicates higher risk than the reference; this is not an exact Shapley value."
        )


def page_global_explanation() -> None:
    st.subheader("Global explanations and model validation")
    st.caption(
        "Figures summarize training, internal validation, and external validation results "
        "for the final four-model Bagging ensemble."
    )
    options = {
        "Final 9-variable global SHAP importance": ASSET_DIR / "global/Final_9_SHAP_Global_Importance.pdf",
        "ROC comparison across three cohorts": ASSET_DIR / "validation/Three_Cohort_ROC_Comparison.pdf",
        "Calibration comparison across three cohorts": ASSET_DIR / "validation/Three_Cohort_Calibration_Comparison.pdf",
        "Key metrics at the locked validation threshold": ASSET_DIR / "validation/Three_Cohort_Key_Metric_Bars.pdf",
    }
    selected = st.selectbox("Select an explanation figure", list(options))
    pdf_download_or_embed(options[selected], height=760)

    st.markdown("### Three-cohort performance at the locked validation threshold")
    metrics = load_metric_table()
    columns = [
        "Cohort",
        "Dataset_role",
        "N",
        "Events",
        "AUC",
        "AUPRC",
        "Brier_Score",
        "Log_Loss",
        "Sensitivity",
        "Specificity",
        "F1",
        "MCC",
    ]
    available = [column for column in columns if column in metrics.columns]
    st.dataframe(metrics[available], hide_index=True, width="stretch")
    st.download_button(
        "Download complete three-cohort metrics (CSV)",
        data=metrics.to_csv(index=False, encoding="utf-8-sig"),
        file_name="three_cohort_performance_locked_threshold.csv",
        mime="text/csv",
        width="stretch",
    )
    st.warning(
        "The TY-Validation external AUC is 0.824, but the expected number of events is approximately "
        "2.51 times the observed number. Discrimination is preserved, whereas absolute probabilities "
        "are overestimated. The uncalibrated probability should not be interpreted as the true risk in TY patients."
    )
    st.caption(
        "The locked validation threshold shown here is separate from the web risk categories "
        "(<20%, 20%–50%, >50%)."
    )


def page_batch_prediction() -> None:
    st.subheader("Batch prediction and download")
    template_path = DATA_DIR / "sample_batch_template.csv"
    st.download_button(
        "Download batch prediction template (CSV)",
        data=template_path.read_bytes(),
        file_name="fungal_infection_batch_template.csv",
        mime="text/csv",
        width="stretch",
    )
    uploaded = st.file_uploader("Upload a CSV containing the 9 required variable columns", type=["csv"])
    if uploaded is None:
        st.info(
            "After upload, the app reports the four base-model probabilities, "
            "final Bagging probability, and risk category."
        )
        return
    try:
        input_df = pd.read_csv(uploaded)
        with st.spinner(f"Predicting {len(input_df)} records..."):
            predictions = predict_bundle(input_df)
        result = pd.concat([input_df.reset_index(drop=True), predictions.reset_index(drop=True)], axis=1)
        st.dataframe(result, hide_index=True, width="stretch")
        st.download_button(
            "Download batch prediction results (CSV)",
            data=result.to_csv(index=False, encoding="utf-8-sig"),
            file_name="fungal_infection_batch_prediction_results.csv",
            mime="text/csv",
            width="stretch",
        )
    except Exception as exc:
        st.error(f"Batch prediction failed: {exc}")


def page_deployment_notes() -> None:
    st.subheader("Deployment and usage notes")
    st.markdown(
        """
        **Model and risk categories**

        - Model: `final_RF_Neural_Network_Bagging_model.joblib`
        - Base models: RF, HistGradientBoosting, Neural Network, and MLP Shallow
        - Each base model contains 10 grouped-bootstrap fits, for 40 probability models in total
        - Web risk categories: low `<20%`, medium `20%–50%`, high `>50%`
        - Validation metrics use the locked training OOF-F1 threshold of `0.20034104`

        **Local execution**

        ```bash
        python -m pip install -r requirements.txt
        streamlit run app.py
        ```

        **Model storage**

        The compressed model is approximately 201 MB and is stored as a GitHub Release asset.
        The application downloads it to a temporary cache on first use and verifies its SHA-256 hash.

        **Research-use statement**

        This application is a research decision-support prototype. It does not replace physician judgment,
        microbiology, imaging, or formal infectious-disease consultation. Antifungal treatment decisions
        must follow clinical assessment and local protocols.
        """
    )
    st.markdown(
        "<div class='warning-card'><b>External calibration warning:</b> "
        "The expected-to-observed event ratio in TY-Validation is 2.505, indicating overestimation "
        "of absolute risk. External recalibration and prospective validation are required before use in "
        "the TY population.</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_style()
    reference = load_reference()
    st.title("OncoFungalRisk: Oncology Fungal Infection Risk Prediction Model")
    st.markdown(
        "<div class='page-subtitle'>A clinical prediction tool for fungal infection risk in oncology patients</div>",
        unsafe_allow_html=True,
    )

    st.sidebar.header("Model notes")
    st.sidebar.markdown(
        "<div class='about-card'>Enter the 9 clinical variables to obtain four base-model probabilities, "
        "the final Bagging probability, a risk category, and approximate local feature contributions.</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.subheader("Risk categories")
    st.sidebar.markdown(
        f"""
        - **Low risk:** < {reference['medium_risk_cutoff']:.0%}
        - **Medium risk:** {reference['medium_risk_cutoff']:.0%} – {reference['high_risk_cutoff']:.0%}
        - **High risk:** > {reference['high_risk_cutoff']:.0%}
        """
    )
    st.sidebar.subheader("Validation summary")
    st.sidebar.markdown(
        "- ZN-Training OOF AUC: 0.9074\n"
        "- ZN-Testing AUC: 0.9044\n"
        "- TY-Validation AUC: 0.8241\n"
        "- TY external calibration: absolute risk overestimation"
    )
    st.sidebar.caption(
        "Model: GitHub Release asset, downloaded on first use and verified by SHA-256"
    )

    tabs = st.tabs(
        [
            "Single-patient prediction",
            "Global explanations and validation",
            "Batch prediction and download",
            "Deployment and usage notes",
        ]
    )
    with tabs[0]:
        try:
            load_model_bundle()
            page_single_patient()
        except Exception as exc:
            st.error(f"Model loading or prediction failed: {exc}")
    with tabs[1]:
        page_global_explanation()
    with tabs[2]:
        page_batch_prediction()
    with tabs[3]:
        page_deployment_notes()


if __name__ == "__main__":
    main()

