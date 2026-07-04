import streamlit as st
import pandas as pd
import json
from utils import ml_models
import os
from sklearn.metrics import roc_curve, auc
import plotly.graph_objects as go


def plot_roc(y_true, y_score):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC (AUC = {roc_auc:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash"), name="Random"))
    fig.update_layout(title="ROC Curve", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", template="plotly_dark")
    return fig


def main():
    st.markdown("## Prediction / ML Modeling")

    if "df" not in st.session_state:
        st.info("No dataset loaded. Go to Upload to add a dataset.")
        return

    df = st.session_state["df"]

    target = st.selectbox("Select target column", options=[None] + list(df.columns))
    if not target:
        st.info("Select a target column to build models.")
        return

    detected = ml_models.detect_task_type(df, target)
    st.write(f"Detected task type: **{detected}**")

    features = st.multiselect("Features (leave empty to use all other columns)", options=[c for c in df.columns if c != target])

    available_models = list(ml_models._model_registry(detected).keys())
    chosen = st.multiselect("Models to run", options=available_models, default=available_models)

    test_size = st.slider("Test size", min_value=0.05, max_value=0.5, value=0.2, step=0.05)
    if st.button("Run training"):
        with st.spinner("Training models..."):
            res = ml_models.train_and_evaluate(df, target, task=detected, features=features if features else None, models=chosen, test_size=test_size)
            # store results in session for reports
            st.session_state["ml_results"] = res
            st.session_state["prediction_target"] = target
        st.success("Training complete")
        st.write("Best model:", res.get("best_model"))

        # show results table
        rows = []
        for name, info in res["results"].items():
            if "error" in info:
                rows.append({"model": name, "error": info["error"]})
                continue
            row = {"model": name}
            for k, v in info.items():
                if k == "model":
                    continue
                if isinstance(v, (int, float, str)) or v is None:
                    row[k] = v
            rows.append(row)

        st.dataframe(pd.DataFrame(rows).fillna(""))

        # allow saving best model
        best = res.get("best_model")
        if best and "model" in res["results"][best]:
            if st.button("Save best model"):
                models_dir = os.path.join(os.getcwd(), "models")
                os.makedirs(models_dir, exist_ok=True)
                path = os.path.join(models_dir, f"model_{best}.joblib")
                ml_models.save_model(res["results"][best]["model"], path)
                st.success(f"Saved model to {path}")

        # if classification and binary and probability available, show ROC
        if detected == "classification" and best:
            info = res["results"][best]
            if "roc_auc" in info and info["roc_auc"] is not None:
                st.write(f"ROC AUC: {info['roc_auc']}")
                # we need to recompute ROC on test set via the saved model
                pipeline = info.get("model")
                if pipeline is not None:
                    X = df.drop(columns=[target]) if not features else df[features]
                    y = df[target]
                    try:
                        y_score = pipeline.predict_proba(X)[:, 1]
                        fig = plot_roc(y, y_score)
                        st.plotly_chart(fig, use_container_width=True)
                    except Exception:
                        st.info("Unable to compute ROC from pipeline on full dataset")
