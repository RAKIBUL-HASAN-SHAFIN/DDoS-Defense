import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path


@st.cache_resource
def load_artifacts(base_dir: Path):
    model_path = base_dir / "best_model.pkl"
    scaler_path = base_dir / "scaler.pkl"
    features_path = base_dir / "selected_features.pkl"
    info_path = base_dir / "deployment_info.json"

    if not model_path.exists():
        return None, None, None, None, (
            f"`best_model.pkl` not found in {base_dir}. "
            "Run notebook export cell first."
        )

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path) if scaler_path.exists() else None
    selected_features = joblib.load(features_path) if features_path.exists() else None

    deploy_info = None
    if info_path.exists():
        with open(info_path, "r", encoding="utf-8") as f:
            deploy_info = json.load(f)

    # Feature priority: selected_features.pkl -> model feature_names_in_ -> fallback
    if selected_features is not None and len(selected_features) > 0:
        feature_cols = list(selected_features)
    else:
        feature_names = getattr(model, "feature_names_in_", None)
        if feature_names is not None and len(feature_names) > 0:
            feature_cols = list(feature_names)
        else:
            feature_cols = [
                "pktcount",
                "bytecount",
                "dur",
                "dur_nsec",
                "tot_dur",
                "flows",
                "packetins",
                "pktperflow",
                "byteperflow",
                "pktrate",
                "Pairflow",
                "Protocol",
                "port_no",
                "tx_bytes",
                "rx_bytes",
                "tx_kbps",
                "rx_kbps",
                "tot_kbps",
            ]

    return model, scaler, feature_cols, deploy_info, None


def _default_value_for_feature(col: str):
    defaults = {
        "pktcount": 10,
        "bytecount": 1000,
        "dur": 1.0,
        "dur_nsec": 0,
        "tot_dur": 1.0,
        "flows": 1,
        "packetins": 1,
        "pktperflow": 10,
        "byteperflow": 1000,
        "pktrate": 10.0,
        "Pairflow": 1,
        "Protocol": 6,
        "port_no": 80,
        "tx_bytes": 500,
        "rx_bytes": 500,
        "tx_kbps": 50.0,
        "rx_kbps": 50.0,
        "tot_kbps": 100.0,
    }
    return defaults.get(col, 0.0)


def _build_input_widget(col: str, default):
    binary_like = {"Pairflow", "label", "attack", "is_attack", "target"}
    small_cat_like = {"Protocol", "port_no"}
    int_like = {
        "pktcount",
        "bytecount",
        "dur_nsec",
        "flows",
        "packetins",
        "pktperflow",
        "byteperflow",
        "Pairflow",
        "Protocol",
        "port_no",
        "tx_bytes",
        "rx_bytes",
    }

    if col in binary_like:
        return st.sidebar.selectbox(col, options=[0, 1], index=int(default) if default in (0, 1) else 0)
    if col in small_cat_like:
        opts = [0, 1, 2, 3, 4, 5, 6, 17]
        idx = opts.index(int(default)) if int(default) in opts else 0
        return st.sidebar.selectbox(col, options=opts, index=idx)
    if col in int_like:
        return st.sidebar.number_input(col, value=int(default), step=1, format="%d")
    return st.sidebar.number_input(col, value=float(default), step=0.1, format="%.4f")


def _predict(model, scaler, input_df):
    X = input_df.copy()
    if scaler is not None:
        X = scaler.transform(X)
    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(X)[:, 1][0])
    pred = int(model.predict(X)[0])
    return pred, proba


st.set_page_config(page_title="DDoS Attack Detection Dashboard", layout="wide")
st.title("DDoS Attack Detection Dashboard")
st.markdown(
    "Storytelling app aligned with `DDoS_Detection_Ensemble.ipynb` artifacts "
    "(`best_model.pkl`, `scaler.pkl`, `selected_features.pkl`, `deployment_info.json`)."
)

app_dir = Path(__file__).parent if "__file__" in dir() else Path(".")
model, scaler, feature_cols, deploy_info, load_err = load_artifacts(app_dir)
if load_err:
    st.error(load_err)
    st.stop()

class_names = None
if deploy_info and isinstance(deploy_info, dict):
    class_names = deploy_info.get("metadata", {}).get("target_classes", None)

with st.sidebar:
    st.header("Traffic Feature Inputs")
    st.caption("These features follow selected_features/model feature order.")
    inputs = {}
    for col in feature_cols:
        inputs[col] = _build_input_widget(col, _default_value_for_feature(col))

# Build ordered input row
input_df = pd.DataFrame([{c: inputs[c] for c in feature_cols}], columns=feature_cols)

try:
    pred, proba = _predict(model, scaler, input_df)
except Exception as e:
    st.error(f"Prediction failed: {e}")
    st.info("Check that model/scaler/features artifacts come from the same notebook run.")
    st.stop()

# ---- Story panel 1 ----
left, right = st.columns([1.1, 1.9], gap="large")
with left:
    st.subheader("Detection Result")
    if proba is not None:
        st.metric("Estimated Attack Probability (class 1)", f"{proba:.2%}")
        st.progress(min(max(int(round(proba * 100)), 0), 100))
    else:
        st.metric("Estimated Attack Probability (class 1)", "N/A")

    pred_text = "DDoS attack traffic (class 1)" if pred == 1 else "benign / non-attack traffic (class 0)"
    if class_names and pred < len(class_names):
        pred_text = f"{pred_text} | label: {class_names[pred]}"

    if pred == 1:
        st.warning(f"Model predicts **{pred_text}**.")
    else:
        st.success(f"Model predicts **{pred_text}**.")

with right:
    st.subheader("Risk Story Graph")
    if proba is not None:
        risk_story = pd.DataFrame(
            {
                "Stage": ["Low (0.0)", "Decision Threshold (0.5)", "Your Attack Risk"],
                "Probability": [0.0, 0.5, proba],
            }
        ).set_index("Stage")
        st.line_chart(risk_story)
    else:
        st.info("Model has no `predict_proba`; showing class prediction only.")

# ---- Story panel 2 ----
st.subheader("Input Profile Story (All Model Features)")
scaled = []
for col in feature_cols:
    base = float(_default_value_for_feature(col))
    val = float(inputs[col])
    denom = abs(base) if abs(base) > 1e-9 else 1.0
    scaled.append((val - base) / denom)

profile_df = pd.DataFrame(
    {
        "feature": feature_cols,
        "input_value": [float(inputs[c]) for c in feature_cols],
        "relative_change_vs_default": scaled,
    }
).set_index("feature")

st.caption("Relative change vs baseline defaults (top 20 features shown).")
st.bar_chart(profile_df["relative_change_vs_default"].head(min(20, len(profile_df))))
with st.expander("Show full ordered input table"):
    st.dataframe(profile_df, use_container_width=True)

# ---- Story panel 3 ----
st.subheader("What-if Sensitivity Story")
selected_feature = st.selectbox(
    "Choose a feature for what-if analysis",
    options=feature_cols,
    index=0,
)

current_val = float(inputs[selected_feature])
base_val = float(_default_value_for_feature(selected_feature))
anchor = base_val if abs(base_val) > 1e-9 else max(abs(current_val), 1.0)
lo = current_val - 0.5 * anchor
hi = current_val + 0.5 * anchor
if np.isclose(lo, hi):
    hi = lo + 1.0

int_like = {"pktcount", "bytecount", "dur_nsec", "flows", "packetins", "pktperflow", "byteperflow", "Pairflow", "Protocol", "port_no", "tx_bytes", "rx_bytes"}
if selected_feature in int_like:
    lo_i = int(np.floor(lo))
    hi_i = int(np.ceil(hi))
    if lo_i == hi_i:
        hi_i = lo_i + 1
    grid = np.arange(lo_i, hi_i + 1)
else:
    grid = np.linspace(lo, hi, 30)

what_if_probs = []
for v in grid:
    row = input_df.copy()
    row[selected_feature] = float(v)
    p_hat, pr_hat = _predict(model, scaler, row)
    what_if_probs.append(float(pr_hat if pr_hat is not None else p_hat))

what_if_df = pd.DataFrame({"feature_value": grid, "predicted_risk": what_if_probs}).set_index("feature_value")
st.line_chart(what_if_df)

dist_col1, dist_col2 = st.columns(2, gap="large")
with dist_col1:
    st.caption("Distribution of what-if risk values")
    st.bar_chart(pd.Series(what_if_probs).value_counts(bins=12, sort=False))
with dist_col2:
    st.caption("Current feature value marker")
    marker_df = pd.DataFrame({"current_value": [current_val]}, index=[selected_feature])
    st.bar_chart(marker_df)

st.caption("Educational use only. Not a substitute for production SOC response process.")
