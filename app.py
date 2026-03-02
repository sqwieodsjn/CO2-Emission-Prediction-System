import logging
import os
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import (
    DATA_PATH,
    MODEL_PATH,
    PROJECT_TITLE,
    STYLE_PATH,
    ensure_directories,
)
from hf_api import generate_ai_response
from predict import get_dataset_summary, load_artifacts, predict_from_row
from train import train_if_needed, train_models


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("app")


st.set_page_config(
    page_title=PROJECT_TITLE,
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_css() -> None:
    if os.path.exists(STYLE_PATH):
        with open(STYLE_PATH, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def cached_load_model():
    model, meta = load_artifacts()
    if model is None:
        try:
            model, _, _ = train_if_needed()
        except Exception as exc:
            logger.exception("Could not load or train model: %s", exc)
            return None, meta
    return model, meta


def render_dashboard():
    st.title("📊 Dashboard")

    summary = get_dataset_summary()
    model_exists = os.path.exists(MODEL_PATH)

    col1, col2, col3 = st.columns(3)
    with col1:
        rows = summary.get("rows", 0)
        cols = summary.get("cols", 0)
        st.metric("Dataset Rows", f"{rows:,}")
        st.metric("Dataset Columns", f"{cols}")
    with col2:
        acc_placeholder = "-"
        st.metric("Model Accuracy", acc_placeholder)
    with col3:
        st.metric("Model Status", "Trained" if model_exists else "Not trained")

    st.markdown("### Class Distribution")
    class_dist = summary.get("class_distribution")
    if class_dist:
        labels = list(class_dist.keys())
        values = list(class_dist.values())
        fig = px.bar(
            x=labels,
            y=values,
            labels={"x": "Class", "y": "Count"},
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Class distribution unavailable. Ensure the target column is categorical.")


def render_ticket_classifier():
    st.title("🎫 Ticket Classifier")
    st.write(
        "Provide vehicle details to predict the CO2 emission class using the trained model."
    )

    model, _ = cached_load_model()
    if model is None:
        st.error("Model is not available. Please train it from the Admin Panel.")
        return

    # Dynamically build input form based on dataset schema
    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as exc:
        st.error(f"Unable to read dataset: {exc}")
        return

    if df.shape[1] < 2:
        st.error("Dataset does not have enough columns to make predictions.")
        return

    target_col = df.columns[-1]
    feature_cols = [c for c in df.columns if c != target_col]

    st.subheader("Input Features")
    cols = st.columns(2)

    row: Dict[str, Any] = {}
    for idx, col_name in enumerate(feature_cols):
        col_series = df[col_name]
        with cols[idx % 2]:
            if pd.api.types.is_numeric_dtype(col_series):
                default_val = float(col_series.median())
                value = st.number_input(
                    col_name,
                    value=default_val,
                )
                row[col_name] = value
            else:
                options = sorted(col_series.dropna().unique().tolist())
                default = options[0] if options else ""
                value = st.selectbox(
                    col_name,
                    options=options,
                    index=0 if options else 0,
                )
                row[col_name] = value

    if st.button("Classify Ticket"):
        with st.spinner("Classifying..."):
            pred, confidence = predict_from_row(model, row)
        st.success("Prediction complete.")
        st.markdown(f"**Predicted Class:** `{pred}`")
        st.markdown(f"**Confidence:** `{confidence:.2%}`")


def render_ai_response():
    st.title("🤖 AI Response Generator")
    st.write("Use an LLM to generate a professional response to a ticket.")

    ticket_text = st.text_area("Ticket content", height=220)

    if st.button("Generate Response"):
        if not ticket_text.strip():
            st.warning("Please enter some text.")
            return
        with st.spinner("Contacting LLM..."):
            response = generate_ai_response(ticket_text)
        st.success("Response generated.")
        st.markdown("### Suggested Reply")
        st.write(response)


def render_model_analytics():
    st.title("📈 Model Analytics")
    st.write("Visualize model performance and feature importance where available.")
    st.info(
        "Detailed analytics are produced during training. "
        "For full reports, check the training logs."
    )


def render_admin_panel():
    st.title("🛠️ Admin Panel")

    st.markdown("### Upload New Dataset")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            df.to_csv(DATA_PATH, index=False)
            st.success("New dataset uploaded successfully.")
        except Exception as exc:
            logger.exception("Failed to upload dataset: %s", exc)
            st.error(f"Failed to upload dataset: {exc}")

    st.markdown("---")
    st.markdown("### Retrain Model")
    if st.button("Retrain Now"):
        with st.spinner("Retraining model..."):
            try:
                train_models()
                # Clear cached model so new artifacts are used
                cached_load_model.clear()
                st.success("Model retrained successfully.")
            except Exception as exc:
                logger.exception("Retraining failed: %s", exc)
                st.error(f"Retraining failed: {exc}")


def main():
    ensure_directories()
    _load_css()

    with st.sidebar:
        st.markdown("## 🌍 Navigation")
        page = st.radio(
            "Go to",
            options=[
                "Dashboard",
                "Ticket Classifier",
                "AI Response Generator",
                "Model Analytics",
                "Admin Panel",
            ],
        )

    if page == "Dashboard":
        render_dashboard()
    elif page == "Ticket Classifier":
        render_ticket_classifier()
    elif page == "AI Response Generator":
        render_ai_response()
    elif page == "Model Analytics":
        render_model_analytics()
    elif page == "Admin Panel":
        render_admin_panel()


if __name__ == "__main__":
    main()

