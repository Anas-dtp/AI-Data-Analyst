import streamlit as st
from utils import eda, visualizations


def main():
    st.markdown("## Visualizations")

    if "df" not in st.session_state:
        st.info("No dataset loaded. Go to Upload to add a dataset.")
        return

    df = st.session_state["df"]

    st.markdown("### Chart Templates")
    template = st.selectbox("Template", ["Top K", "Grouped Bar", "Stacked Bar", "Time Series", "Stacked Area"])

    if template == "Top K":
        col = st.selectbox("Column", options=list(df.columns))
        k = st.slider("Top K", min_value=3, max_value=50, value=10)
        if st.button("Generate"):
            fig = visualizations.top_k_bar(df, col, k)
            st.plotly_chart(fig, use_container_width=True)
            st.download_button("Download chart (HTML)", fig.to_html(), file_name="chart_topk.html")

    if template == "Grouped Bar":
        x = st.selectbox("X", options=list(df.columns))
        y = st.selectbox("Y (numeric)", options=list(df.select_dtypes(include=["number"]).columns))
        color = st.selectbox("Group by", options=list(df.columns))
        if st.button("Generate Grouped Bar"):
            fig = visualizations.grouped_bar(df, x, y, color)
            st.plotly_chart(fig, use_container_width=True)
            st.download_button("Download chart (HTML)", fig.to_html(), file_name="chart_grouped_bar.html")

    if template == "Stacked Bar":
        x = st.selectbox("X", options=list(df.columns), key="stack_x")
        y = st.selectbox("Y (numeric)", options=list(df.select_dtypes(include=["number"]).columns), key="stack_y")
        color = st.selectbox("Stack by", options=list(df.columns), key="stack_color")
        if st.button("Generate Stacked Bar"):
            fig = visualizations.stacked_bar(df, x, y, color)
            st.plotly_chart(fig, use_container_width=True)
            st.download_button("Download chart (HTML)", fig.to_html(), file_name="chart_stacked_bar.html")

    if template == "Time Series":
        time_col = st.selectbox("Time column", options=list(df.columns))
        val_col = st.selectbox("Value column", options=list(df.select_dtypes(include=["number"]).columns))
        freq = st.selectbox("Resample frequency (optional)", options=[None, "D", "W", "M", "Q", "Y"])
        if st.button("Generate Time Series"):
            fig = visualizations.time_series(df, time_col, val_col, freq)
            st.plotly_chart(fig, use_container_width=True)
            st.download_button("Download chart (HTML)", fig.to_html(), file_name="chart_time_series.html")

    if template == "Stacked Area":
        x = st.selectbox("X", options=list(df.columns), key="area_x")
        y = st.selectbox("Y (numeric)", options=list(df.select_dtypes(include=["number"]).columns), key="area_y")
        color = st.selectbox("Color", options=list(df.columns), key="area_color")
        if st.button("Generate Stacked Area"):
            fig = visualizations.stacked_area(df, x, y, color)
            st.plotly_chart(fig, use_container_width=True)
            st.download_button("Download chart (HTML)", fig.to_html(), file_name="chart_stacked_area.html")

    st.markdown("---")
    st.markdown("### Quick EDA Charts")
    col = st.selectbox("Quick column for histogram", options=list(df.columns), key="quick_hist_col")
    if st.button("Histogram Quick"):
        fig = eda.hist_plot(df, col)
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download chart (HTML)", fig.to_html(), file_name="chart_hist.html")
