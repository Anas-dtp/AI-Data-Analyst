import streamlit as st
import pandas as pd
from utils import statistics, eda, quality


def main():
    st.markdown("## Statistics & Data Quality")

    if "df" not in st.session_state:
        st.info("No dataset loaded. Go to Upload to add a dataset.")
        return

    df = st.session_state["df"]

    st.markdown("### Dataset Overview")
    stats = statistics.dataset_statistics(df)
    st.write({"Rows": stats["num_rows"], "Columns": stats["num_cols"], "Numeric columns": stats["numeric_cols"]})

    st.markdown("### Data Quality Score")
    q = quality.compute_quality(df)
    score = q["score"]
    cols = st.columns([1, 2])
    cols[0].metric("Data Quality", f"{score}/100")
    with cols[1]:
        st.write("Breakdown:")
        bd = q["breakdown"]
        st.write(f"Missing: {bd['missing_count']} ({bd['missing_pct']:.2%})")
        st.write(f"Duplicates: {bd['duplicates']} ({bd['duplicates_pct']:.2%})")
        st.write(f"Outlier (avg pct): {bd['outlier_pct']:.2%}")
        if bd["wrong_dtype_cols"]:
            st.write(f"Columns with likely wrong dtype: {bd['wrong_dtype_cols']}")
        st.write(f"Inconsistent columns: {bd['inconsistent_columns']}")

    st.markdown("---")
    st.markdown("### Column Statistics")
    col = st.selectbox("Select column", options=list(df.columns))
    if st.button("Compute stats"):
        col_stats = statistics.column_stats(df, col)
        st.json(col_stats)

    st.markdown("---")
    st.markdown("### Correlation Matrix (numeric)")
    corr_fig = eda.heatmap_corr(df)
    st.plotly_chart(corr_fig, use_container_width=True)

    st.markdown("### Covariance (numeric)")
    cov = stats["covariance"]
    st.dataframe(cov)
