from __future__ import annotations

import base64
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
                    f"模型SHA-256校验失败：{candidate}。"
                    f"期望 {EXPECTED_MODEL_SHA256}，实际 {actual_sha256}。"
                )
            return joblib.load(candidate)

    model_url = secret_or_env("MODEL_URL")
    if not model_url:
        raise FileNotFoundError(
            "未找到模型文件，且未配置MODEL_URL。请在Streamlit Secrets中设置GitHub Release附件地址。"
        )
    download_release_model(model_url, MODEL_CACHE_PATH)
    actual_sha256 = sha256_file(MODEL_CACHE_PATH)
    if actual_sha256 != EXPECTED_MODEL_SHA256:
        MODEL_CACHE_PATH.unlink(missing_ok=True)
        raise ValueError(
            f"Release模型SHA-256校验失败。期望 {EXPECTED_MODEL_SHA256}，实际 {actual_sha256}。"
        )
    return joblib.load(MODEL_CACHE_PATH)


@st.cache_data(show_spinner=False)
def load_metric_table() -> pd.DataFrame:
    table = pd.read_csv(MODEL_METRICS_PATH)
    return table[table["Metric_set"] == "Locked training OOF-F1 threshold"].copy()


def yes_no_label(value: int | float) -> str:
    return "是" if int(value) == 1 else "否"


def risk_level(probability: float, threshold: float, low_cutoff: float) -> str:
    if probability >= threshold:
        return "高风险"
    if probability >= low_cutoff:
        return "中风险"
    return "低风险"


def risk_presentation(probability: float, threshold: float, low_cutoff: float) -> tuple[str, str, str]:
    if probability >= threshold:
        return "高度关注", "risk-high", "🔴"
    if probability >= low_cutoff:
        return "加强监测", "risk-intermediate", "🟡"
    return "常规监测", "risk-low", "🟢"


def validate_and_prepare_input(input_df: pd.DataFrame, bundle: dict, reference: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = list(bundle["features"])
    missing = sorted(set(features) - set(input_df.columns))
    if missing:
        raise ValueError(f"缺少必需变量：{', '.join(missing)}")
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
            raise ValueError(f"模型包缺少基础模型：{model_name}")
        model_input = numeric[features] if model_name in TREE_MODELS else raw[features]
        probabilities = [model.predict_proba(model_input)[:, 1] for model in bundle["models"][model_name]]
        component_probabilities[model_name] = np.mean(np.vstack(probabilities), axis=0)
    output = pd.DataFrame(component_probabilities)
    output["Final_Bagging"] = output[list(bundle["base_models"])].mean(axis=1)
    threshold = float(reference["locked_threshold"])
    low_cutoff = float(reference["low_risk_cutoff"])
    output["Risk_Level"] = output["Final_Bagging"].apply(lambda value: risk_level(value, threshold, low_cutoff))
    output["Risk_Threshold"] = threshold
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
                "变量": feature,
                "当前值": patient.iloc[0][feature],
                "参考值": defaults[feature],
                "近似贡献": base_probability - altered_probability,
            }
        )
    table = pd.DataFrame(rows)
    table["绝对贡献"] = table["近似贡献"].abs()
    return table.sort_values("绝对贡献", ascending=False).reset_index(drop=True)


def clinical_guidance(probability: float, threshold: float, low_cutoff: float) -> list[tuple[str, list[str]]]:
    if probability >= threshold:
        return [
            (
                "高风险：建议尽快进行综合临床评估",
                [
                    "结合体温、白细胞、感染灶症状及影像/微生物检查，评估当前是否存在活动性感染。",
                    "复核近期抗菌药物暴露、中心静脉导管、导尿管、机械通气及住院时间等可干预因素。",
                    "如临床怀疑侵袭性真菌感染，及时请感染/血液/重症等相关团队会诊，并依据院内流程完善培养、影像或其他检查。",
                    "不要仅依据本模型概率启动抗真菌治疗；药物选择、剂量与疗程应由临床团队结合病原学和患者状态决定。",
                ],
            ),
            (
                "监测重点",
                [
                    "住院期间加强体温、感染症状、WBC及器官功能监测。",
                    "如出现新的发热、呼吸困难、低血压或感染灶变化，应及时复评。",
                ],
            ),
        ]
    if probability >= low_cutoff:
        return [
            (
                "中风险：建议加强监测和风险因素复核",
                [
                    "复查体温、WBC及相关感染指标，结合症状判断是否需要进一步微生物或影像检查。",
                    "评估抗菌药物使用时间、各类导管、手术和住院时长等可修改风险因素。",
                    "若患者临床状态发生变化，应重新运行模型并进行临床复评。",
                ],
            ),
            (
                "随访",
                [
                    "维持常规查房与感染监测，记录新的症状、检验异常和侵入性操作。",
                ],
            ),
        ]
    return [
        (
            "低风险：按常规流程监测",
            [
                "继续执行常规体温、WBC和感染症状监测。",
                "保持导管、抗菌药物和院内感染防控管理。",
                "若出现发热、白细胞异常、感染症状或新增侵入性操作，应重新评估风险。",
            ],
        )
    ]


def pdf_download_or_embed(path: Path, height: int = 720) -> None:
    if not path.exists():
        st.info(f"未找到图表文件：{path.name}")
        return
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("utf-8")
    st.download_button(
        label=f"下载 {path.name}",
        data=data,
        file_name=path.name,
        mime="application/pdf",
        width="stretch",
    )
    st.markdown(
        f'<iframe src="data:application/pdf;base64,{b64}" width="100%" '
        f'height="{height}" type="application/pdf"></iframe>',
        unsafe_allow_html=True,
    )


def single_patient_form() -> pd.DataFrame | None:
    reference = load_reference()
    defaults = reference["defaults"]
    limits = reference["input_limits"]
    st.subheader("输入9个患者变量")
    with st.form("single_patient_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("#### 住院与侵入性暴露")
            hospital_days = st.number_input(
                "真菌感染前住院时间（天）",
                min_value=float(limits["Length of hospital stay before FI (days)"][0]),
                max_value=float(limits["Length of hospital stay before FI (days)"][1]),
                value=float(defaults["Length of hospital stay before FI (days)"]),
                step=1.0,
            )
            central_hours = st.number_input(
                "中心静脉导管留置时长（小时）",
                min_value=0.0,
                max_value=float(limits["Duration of central venous catheterization (hours)"][1]),
                value=float(defaults["Duration of central venous catheterization (hours)"]),
                step=1.0,
            )
            urinary_hours = st.number_input(
                "导尿管留置时长（小时）",
                min_value=0.0,
                max_value=float(limits["Duration of urinary catheterization (hours)"][1]),
                value=float(defaults["Duration of urinary catheterization (hours)"]),
                step=1.0,
            )
        with col2:
            st.markdown("#### 抗感染与实验室指标")
            antibiotic_days = st.number_input(
                "抗菌药物暴露时长（天）",
                min_value=0.0,
                max_value=float(limits["Duration of antibiotic exposure (days)"][1]),
                value=float(defaults["Duration of antibiotic exposure (days)"]),
                step=1.0,
            )
            surgery_hours = st.number_input(
                "手术时长（小时）",
                min_value=0.0,
                max_value=float(limits["Duration of surgery (hours)"][1]),
                value=float(defaults["Duration of surgery (hours)"]),
                step=0.5,
            )
            wbc = st.number_input(
                "WBC（×10⁹/L）",
                min_value=0.0,
                max_value=float(limits["WBC"][1]),
                value=float(defaults["WBC"]),
                step=0.1,
            )
        with col3:
            st.markdown("#### 感染状态与肿瘤分类")
            fever = st.selectbox(
                "发热",
                options=[0, 1],
                index=int(defaults["Fever"]),
                format_func=yes_no_label,
            )
            bacterial_infection = st.selectbox(
                "合并细菌感染",
                options=[0, 1],
                index=int(defaults["Occurrence of bacterial infection"]),
                format_func=yes_no_label,
            )
            cancer_type = st.selectbox(
                "肿瘤细分分类编码",
                options=reference["detailed_cancer_type_options"],
                index=reference["detailed_cancer_type_options"].index(
                    int(defaults["Detailed cancer type"])
                ),
                help="请使用建模数据中的标准分类编码，范围1–11。",
            )
            st.markdown("")
            submitted = st.form_submit_button("预测真菌感染风险", width="stretch")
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
        st.info("输入变量后点击“预测真菌感染风险”。模型概率仅用于研究型风险分层，不替代临床诊断。")
        return
    reference = load_reference()
    threshold = float(reference["locked_threshold"])
    low_cutoff = float(reference["low_risk_cutoff"])
    with st.spinner("正在计算四个基础模型与Bootstrap Bagging概率..."):
        prediction = predict_bundle(patient)
    probability = float(prediction["Final_Bagging"].iloc[0])
    risk_text, css_class, risk_ball = risk_presentation(probability, threshold, low_cutoff)

    st.markdown("---")
    st.markdown("### 预测结果")
    st.markdown(
        "<div class='probability-label'>真菌感染预测概率（Occurrence of fungal infection）</div>",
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
        f"固定阈值：高风险≥{threshold:.2%}；中风险{low_cutoff:.1%}–{threshold:.2%}；低风险<{low_cutoff:.1%}。"
    )

    guidance = clinical_guidance(probability, threshold, low_cutoff)
    st.markdown("<div class='guidance-heading'>临床提示</div>", unsafe_allow_html=True)
    for heading, items in guidance:
        st.markdown(f"<div class='guidance-risk'>{html.escape(heading)}</div>", unsafe_allow_html=True)
        with st.container():
            for item in items:
                st.markdown(f"- {item}")

    with st.expander("查看本患者的近似局部变量贡献", expanded=True):
        with st.spinner("正在比较当前值与训练参考值..."):
            contributions = approximate_local_contributions(patient)
        chart_data = contributions.set_index("变量")["近似贡献"]
        st.bar_chart(chart_data, horizontal=True)
        display = contributions.copy()
        display["近似贡献"] = display["近似贡献"].map(lambda value: f"{value:+.4f}")
        display["绝对贡献"] = display["绝对贡献"].map(lambda value: f"{value:.4f}")
        st.dataframe(display[["变量", "当前值", "参考值", "近似贡献"]], hide_index=True, width="stretch")
        st.caption(
            "局部贡献为模型无关近似：将某一变量替换为训练参考值后，观察最终Bagging概率的变化。"
            "正贡献表示当前值相对参考值提高风险；它不是严格的Shapley值。"
        )


def page_global_explanation() -> None:
    st.subheader("全局解释与模型验证")
    st.caption("图表均来自最终四模型Bagging模型的训练、内部验证和外部验证结果。")
    options = {
        "最终9变量SHAP全局重要性": ASSET_DIR / "global/Final_9_SHAP_Global_Importance.pdf",
        "三数据集ROC比较": ASSET_DIR / "validation/Three_Cohort_ROC_Comparison.pdf",
        "三数据集校准比较": ASSET_DIR / "validation/Three_Cohort_Calibration_Comparison.pdf",
        "锁定阈值下关键指标比较": ASSET_DIR / "validation/Three_Cohort_Key_Metric_Bars.pdf",
    }
    selected = st.selectbox("选择解释图", list(options))
    pdf_download_or_embed(options[selected], height=760)

    st.markdown("### 锁定阈值下的三队列评价")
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
        "下载三队列完整指标CSV",
        data=metrics.to_csv(index=False, encoding="utf-8-sig"),
        file_name="three_cohort_performance_locked_threshold.csv",
        mime="text/csv",
        width="stretch",
    )
    st.warning(
        "TY-Validation外部AUC为0.824，但预测事件数约为实际事件数的2.51倍。"
        "说明该模型在TY人群中的排序能力尚可，但绝对风险概率存在高估，不能直接把预测概率作为未校准的真实风险。"
    )


def page_batch_prediction() -> None:
    st.subheader("批量预测与下载")
    template_path = DATA_DIR / "sample_batch_template.csv"
    st.download_button(
        "下载批量预测模板CSV",
        data=template_path.read_bytes(),
        file_name="fungal_infection_batch_template.csv",
        mime="text/csv",
        width="stretch",
    )
    uploaded = st.file_uploader("上传包含9个变量列的CSV文件", type=["csv"])
    if uploaded is None:
        st.info("上传后将输出四个基础模型概率、最终Bagging概率和风险分层。")
        return
    try:
        input_df = pd.read_csv(uploaded)
        with st.spinner(f"正在预测 {len(input_df)} 条记录..."):
            predictions = predict_bundle(input_df)
        result = pd.concat([input_df.reset_index(drop=True), predictions.reset_index(drop=True)], axis=1)
        st.dataframe(result, hide_index=True, width="stretch")
        st.download_button(
            "下载批量预测结果CSV",
            data=result.to_csv(index=False, encoding="utf-8-sig"),
            file_name="fungal_infection_batch_prediction_results.csv",
            mime="text/csv",
            width="stretch",
        )
    except Exception as exc:
        st.error(f"批量预测失败：{exc}")


def page_deployment_notes() -> None:
    st.subheader("部署与使用说明")
    st.markdown(
        """
        **模型与阈值**

        - 模型：`final_RF_Neural_Network_Bagging_model.joblib`
        - 基础模型：RF、HistGradientBoosting、Neural Network、MLP Shallow
        - 每个基础模型10个分组Bootstrap拟合，共40个概率模型
        - 固定分类阈值：0.20034104，来自ZN-Training分组5折OOF

        **本地运行**

        ```bash
        cd "0.需上传"
        python -m pip install -r requirements.txt
        streamlit run app.py
        ```

        **模型大小**

        原始模型约825 MB，压缩后的joblib约201 MB。模型不进入Git仓库，而是作为GitHub Release
        附件上传。应用首次启动时从 `MODEL_URL` 下载到临时缓存并执行SHA-256校验。

        **研究用途声明**

        本应用是研究型临床决策支持原型，不能替代医生判断、病原学检查、影像检查和正式感染科会诊。
        不应仅依据模型概率启动或调整抗真菌治疗。
        """
    )
    st.markdown(
        "<div class='warning-card'><b>外部校准警示：</b>"
        "TY-Validation的期望/观察事件比为2.505，模型在该外部人群中高估绝对风险。"
        "若面向TY人群使用，应先使用独立数据完成概率重校准和前瞻性验证。</div>",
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

    st.sidebar.header("模型说明")
    st.sidebar.markdown(
        "<div class='about-card'>输入9个临床变量后，系统输出四个基础模型概率、"
        "最终Bagging概率、风险分层和近似局部变量贡献。</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.subheader("风险分层")
    st.sidebar.markdown(
        f"""
        - **低风险：** < {reference['low_risk_cutoff']:.1%}
        - **中风险：** {reference['low_risk_cutoff']:.1%} – {reference['locked_threshold']:.2%}
        - **高风险：** ≥ {reference['locked_threshold']:.2%}
        """
    )
    st.sidebar.subheader("验证摘要")
    st.sidebar.markdown(
        "- ZN-Training OOF AUC：0.9074\n"
        "- ZN-Testing AUC：0.9044\n"
        "- TY-Validation AUC：0.8241\n"
        "- TY外部校准：绝对风险高估"
    )
    st.sidebar.caption("模型：GitHub Release附件，首次启动自动下载并校验SHA-256")

    tabs = st.tabs(["单例风险预测", "全局解释与验证", "批量预测与下载", "部署与使用说明"])
    with tabs[0]:
        try:
            load_model_bundle()
            page_single_patient()
        except Exception as exc:
            st.error(f"模型加载或预测失败：{exc}")
    with tabs[1]:
        page_global_explanation()
    with tabs[2]:
        page_batch_prediction()
    with tabs[3]:
        page_deployment_notes()


if __name__ == "__main__":
    main()

