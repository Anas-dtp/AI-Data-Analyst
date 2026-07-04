import streamlit as st
import pandas as pd
from utils import outliers, eda


def explain_correlation_pairs(df: pd.DataFrame, threshold: float = 0.7):
    num = df.select_dtypes(include=["number"]).corr()
    pairs = []
    cols = num.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a = cols[i]
            b = cols[j]
            val = num.loc[a, b]
            if abs(val) >= threshold:
                desc = "strong positive" if val > 0 else "strong negative"
                pairs.append({"pair": (a, b), "corr": float(val), "desc": desc})
    return pairs


def main():
    st.markdown("## Correlation Analysis & Outlier Detection")

    if "df" not in st.session_state:
        st.info("No dataset loaded. Go to Upload to add a dataset.")
        return

    df = st.session_state["df"]

    st.markdown("### Correlation Matrix")
    corr_fig = eda.heatmap_corr(df)
    st.plotly_chart(corr_fig, use_container_width=True)

    threshold = st.slider("Correlation threshold (absolute)", min_value=0.1, max_value=1.0, value=0.7, step=0.05)
    pairs = explain_correlation_pairs(df, threshold=threshold)
    if pairs:
        st.markdown("**Detected strong correlations**")
        for p in pairs:
            a, b = p["pair"]
            st.write(f"{a} ↔ {b}: {p['corr']:.3f} ({p['desc']}) — check multicollinearity or causal relationships.")
    else:
        st.write("No strong correlations above threshold.")

    st.markdown("---")
    st.markdown("### Outlier Detection")
    method = st.selectbox("Method", ["IQR", "Z-score", "Isolation Forest"]) 
    numeric_cols = list(df.select_dtypes(include=["number"]).columns)
    if not numeric_cols:
        st.info("No numeric columns available for outlier detection.")
        return

    if method in ["IQR", "Z-score"]:
        col = st.selectbox("Column", options=numeric_cols)
        if method == "IQR":
            k = st.slider("IQR k", min_value=1.0, max_value=3.0, value=1.5, step=0.1)
            if st.button("Detect Outliers - IQR"):
                mask = outliers.iqr_outlier_mask(df[col], k=k)
                pct = mask.sum() / max(1, df[col].dropna().shape[0])
                st.write(f"Outliers detected: {int(mask.sum())} ({pct:.2%})")
                st.plotly_chart(outliers.box_with_outliers(df, col, mask), use_container_width=True)
                x = st.selectbox("X (for scatter)", options=numeric_cols, index=0)
                y = st.selectbox("Y (for scatter)", options=numeric_cols, index=min(1, len(numeric_cols)-1))
                st.plotly_chart(outliers.plot_outliers_scatter(df, x, y, mask), use_container_width=True)
        else:
            thresh = st.slider("Z-score threshold", min_value=1.0, max_value=6.0, value=3.0, step=0.5)
            if st.button("Detect Outliers - Z-score"):
                mask = outliers.zscore_outlier_mask(df[col], thresh=thresh)
                pct = mask.sum() / max(1, df[col].dropna().shape[0])
                st.write(f"Outliers detected: {int(mask.sum())} ({pct:.2%})")
                st.plotly_chart(outliers.box_with_outliers(df, col, mask), use_container_width=True)
                x = st.selectbox("X (for scatter)", options=numeric_cols, index=0, key="zs_x")
                y = st.selectbox("Y (for scatter)", options=numeric_cols, index=min(1, len(numeric_cols)-1), key="zs_y")
                st.plotly_chart(outliers.plot_outliers_scatter(df, x, y, mask), use_container_width=True)

    else:
        cols = st.multiselect("Columns to use (empty = all numeric)", options=numeric_cols)
        contamination = st.slider("Contamination (expected outlier proportion)", min_value=0.001, max_value=0.5, value=0.05, step=0.001)
        if st.button("Detect Outliers - IsolationForest"):
            mask, scores = outliers.isolation_forest_outliers(df, columns=cols if cols else None, contamination=contamination)
            pct = mask.sum() / max(1, df.shape[0])
            st.write(f"Outliers detected: {int(mask.sum())} ({pct:.2%})")
            st.plotly_chart(eda.heatmap_corr(df[cols] if cols else df.select_dtypes(include=["number"])), use_container_width=True)
            # show top anomaly scores
            df_scores = pd.DataFrame({"score": scores, "outlier": mask})
            st.dataframe(df_scores.sort_values("score").head(50))
            # scatter of first two numeric columns
            two = cols[:2] if cols and len(cols) >= 2 else df.select_dtypes(include=["number"]).columns[:2].tolist()
            if len(two) >= 2:
                st.plotly_chart(outliers.plot_outliers_scatter(df, two[0], two[1], mask), use_container_width=True)

    st.markdown("---")
    st.markdown("### Aggregate Outlier Summary")
    method2 = st.selectbox("Aggregate method for summary", ["iqr", "zscore"], index=0, key="agg_method")
    if st.button("Compute outlier fractions"):
        res = outliers.outlier_summary(df, method=method2)
        st.dataframe(pd.Series(res).sort_values(ascending=False).to_frame("outlier_fraction"))
