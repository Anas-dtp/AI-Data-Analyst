import streamlit as st
import os
import tempfile
from utils import report_generator, eda, visualizations, ai_engine


def main():
    st.markdown("## Reports")

    if "df" not in st.session_state:
        st.info("Load a dataset first in Upload.")
        return

    df = st.session_state["df"]

    include_ai = st.checkbox("Include AI executive summary", value=True)
    include_cleaning = st.checkbox("Include cleaning log", value=True)
    include_corr = st.checkbox("Include correlation heatmap", value=True)
    include_ml = st.checkbox("Include ML results", value=True)
    fi_sort_choice = st.radio("Feature importance sort order in PDF", options=["Descending", "Ascending"], index=0)
    include_fi_csv = st.checkbox("Provide per-model feature-importance CSVs", value=True)
    include_fi_zip = st.checkbox("Bundle per-model CSVs into a single ZIP", value=True)
    include_fi_table_images = st.checkbox("Include full feature-importance table images in PDF", value=False)

    if st.button("Generate PDF Report"):
        with st.spinner("Generating report..."):
            summary = ""
            if include_ai:
                try:
                    summary = ai_engine.summarize_dataset(df)
                except Exception as e:
                    summary = f"(AI summary failed: {e})"

            cleaning_log = st.session_state.get("cleaning_log", []) if include_cleaning else []

            figs = {}
            if include_corr:
                figs["Correlation Matrix"] = eda.heatmap_corr(df)

            # add top histograms for up to 3 numeric columns
            nums = df.select_dtypes(include=["number"]).columns.tolist()[:3]
            for c in nums:
                figs[f"Distribution — {c}"] = eda.distribution_plot(df, c)
            # include ML charts if available
            ml_results = st.session_state.get("ml_results") if include_ml else None
            if ml_results:
                try:
                    import plotly.graph_objects as go
                    import plotly.express as px
                    from sklearn.metrics import roc_curve, auc, confusion_matrix
                    import numpy as np
                except Exception:
                    go = None

                target_col = st.session_state.get("prediction_target")
                X_full = df.drop(columns=[target_col]) if target_col in df.columns else None
                y_full = df[target_col] if target_col in df.columns else None

                for name, info in ml_results.get("results", {}).items():
                    pipeline = info.get("model")
                    # Confusion matrix: prefer stored, else compute
                    cm = info.get("confusion_matrix")
                    try:
                        if cm and go is not None:
                            z = cm
                            x = [f"Pred_{i}" for i in range(len(z[0]))]
                            y = [f"True_{i}" for i in range(len(z))]
                            fig = go.Figure(data=go.Heatmap(z=z, x=x, y=y, colorscale='RdBu'))
                            fig.update_layout(title=f"Confusion Matrix — {name}", template="plotly_dark")
                            figs[f"Confusion Matrix — {name}"] = fig
                        elif pipeline is not None and X_full is not None and y_full is not None:
                            # try compute
                            y_pred = pipeline.predict(X_full)
                            cm2 = confusion_matrix(y_full, y_pred).tolist()
                            z = cm2
                            x = [f"Pred_{i}" for i in range(len(z[0]))]
                            y = [f"True_{i}" for i in range(len(z))]
                            fig = go.Figure(data=go.Heatmap(z=z, x=x, y=y, colorscale='RdBu'))
                            fig.update_layout(title=f"Confusion Matrix — {name}", template="plotly_dark")
                            figs[f"Confusion Matrix — {name}"] = fig
                    except Exception:
                        pass

                    # ROC curve if classifier with predict_proba
                    try:
                        if pipeline is not None and X_full is not None and y_full is not None:
                            if hasattr(pipeline, "predict_proba"):
                                proba = pipeline.predict_proba(X_full)
                                if proba.shape[1] >= 2:
                                    scores = proba[:, 1]
                                    fpr, tpr, _ = roc_curve(y_full, scores)
                                    roc_auc = auc(fpr, tpr)
                                    fig = go.Figure()
                                    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC (AUC={roc_auc:.3f})'))
                                    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash'), name='Random'))
                                    fig.update_layout(title=f"ROC Curve — {name}", template='plotly_dark')
                                    figs[f"ROC — {name}"] = fig
                            elif hasattr(pipeline, "decision_function"):
                                scores = pipeline.decision_function(X_full)
                                fpr, tpr, _ = roc_curve(y_full, scores)
                                roc_auc = auc(fpr, tpr)
                                fig = go.Figure()
                                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC (AUC={roc_auc:.3f})'))
                                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash'), name='Random'))
                                fig.update_layout(title=f"ROC Curve — {name}", template='plotly_dark')
                                figs[f"ROC — {name}"] = fig
                    except Exception:
                        pass

                    # Feature importance (if available)
                    try:
                        if pipeline is not None and X_full is not None:
                            # extract estimator
                            estimator = None
                            if hasattr(pipeline, 'named_steps') and 'estimator' in pipeline.named_steps:
                                estimator = pipeline.named_steps['estimator']
                            else:
                                # fallback last step
                                estimator = pipeline.steps[-1][1] if hasattr(pipeline, 'steps') else None

                            import numpy as _np
                            fi = None
                            if estimator is not None and hasattr(estimator, 'feature_importances_'):
                                fi = _np.array(estimator.feature_importances_)
                            elif estimator is not None and hasattr(estimator, 'coef_'):
                                coef = estimator.coef_
                                if getattr(coef, 'ndim', 1) > 1:
                                    fi = _np.mean(_np.abs(coef), axis=0)
                                else:
                                    fi = _np.abs(coef)

                            if fi is not None:
                                # try to get feature names from preprocessor
                                feature_names = None
                                try:
                                    pre = pipeline.named_steps.get('preprocessor')
                                    if pre is not None and hasattr(pre, 'get_feature_names_out'):
                                        try:
                                            feature_names = pre.get_feature_names_out(X_full.columns)
                                        except Exception:
                                            feature_names = pre.get_feature_names_out()
                                except Exception:
                                    feature_names = None

                                if feature_names is None:
                                    if len(fi) == X_full.shape[1]:
                                        feature_names = X_full.columns.tolist()

                                if feature_names is not None and len(feature_names) == len(fi):
                                    import pandas as _pd
                                    s = _pd.Series(fi, index=feature_names).sort_values(ascending=False).head(15)
                                    fig = px.bar(s.reset_index(), x='index', y=0, labels={'index': 'feature', 0: 'importance'}, template='plotly_dark')
                                    fig.update_layout(title=f"Feature Importance — {name}")
                                    figs[f"Feature Importance — {name}"] = fig
                    except Exception:
                        pass

            tmp_pdf = os.path.join(tempfile.gettempdir(), f"insightiq_report.pdf")
            try:
                ml_results = st.session_state.get("ml_results") if include_ml else None
                fi_sort_desc = True if fi_sort_choice == "Descending" else False
                report_generator.generate_report(tmp_pdf, df, summary=summary, cleaning_log=cleaning_log, figs=figs, ai_insights=summary if include_ai else None, ml_results=ml_results, fi_sort_desc=fi_sort_desc, include_fi_table_images=include_fi_table_images)
                # provide per-model CSV downloads for feature importances if requested
                if include_fi_csv and ml_results:
                    try:
                        import pandas as _pd
                        from io import BytesIO
                        import zipfile
                        csv_map = {}
                        target_col = st.session_state.get("prediction_target")
                        X_full = df.drop(columns=[target_col]) if target_col in df.columns else df
                        for name, info in ml_results.get("results", {}).items():
                            pipeline = info.get("model")
                            if pipeline is None:
                                continue
                            feature_names, importances = report_generator.extract_feature_importances(pipeline, X_full)
                            if feature_names is None or importances is None:
                                continue
                            df_fi = _pd.DataFrame({"feature": feature_names, "importance": importances})
                            df_fi = df_fi.sort_values("importance", ascending=not fi_sort_desc).reset_index(drop=True)
                            csv_bytes = df_fi.to_csv(index=False).encode("utf-8")
                            csv_map[f"feature_importance_{name}.csv"] = csv_bytes
                            st.download_button(f"Download feature importance CSV — {name}", csv_bytes, file_name=f"feature_importance_{name}.csv", mime="text/csv")
                        if include_fi_zip and len(csv_map) > 0:
                            try:
                                buf = BytesIO()
                                with zipfile.ZipFile(buf, mode="w") as z:
                                    for fname, b in csv_map.items():
                                        z.writestr(fname, b)
                                buf.seek(0)
                                st.download_button("Download all feature importance CSVs (ZIP)", buf.read(), file_name="feature_importances.zip", mime="application/zip")
                            except Exception:
                                st.info("Could not create ZIP archive for CSVs")
                    except Exception:
                        st.info("Could not generate feature importance CSVs for some models")
                with open(tmp_pdf, "rb") as f:
                    data = f.read()
                st.download_button("Download PDF", data, file_name="insightiq_report.pdf")
                st.success("Report generated")
            except Exception as e:
                st.error(f"Failed to generate report: {e}")
