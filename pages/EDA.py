import streamlit as st
from utils import eda


def main():
    st.markdown("## Automatic EDA")

    if "df" not in st.session_state:
        st.info("No dataset loaded. Go to Upload to add a dataset.")
        return

    df = st.session_state["df"]

    st.markdown("### Quick Stats")
    st.write(df.describe(include='all').transpose())

    st.markdown("### Charts")
    chart_type = st.selectbox("Chart type", ["Histogram", "Box", "Scatter", "Violin", "Bar", "Line", "Heatmap", "Pair Plot", "Distribution"])

    if chart_type in ["Histogram", "Box", "Violin", "Bar", "Distribution"]:
        col = st.selectbox("Column", options=list(df.columns))
    elif chart_type == "Scatter":
        x = st.selectbox("X", options=list(df.columns))
        y = st.selectbox("Y", options=list(df.columns))
    elif chart_type == "Line":
        x = st.selectbox("X (time) or index", options=list(df.columns))
        y = st.selectbox("Y", options=list(df.columns))
    elif chart_type == "Heatmap":
        pass
    elif chart_type == "Pair Plot":
        num_cols = list(df.select_dtypes(include=["number"]).columns)
        cols = st.multiselect("Columns (empty = all numeric)", options=num_cols)

    if st.button("Generate"):
        if chart_type == "Histogram":
            fig = eda.hist_plot(df, col)
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "Box":
            fig = eda.box_plot(df, col)
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "Violin":
            fig = eda.violin_plot(df, col)
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "Bar":
            fig = eda.bar_plot(df, col)
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "Distribution":
            fig = eda.distribution_plot(df, col)
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "Scatter":
            fig = eda.scatter_plot(df, x, y)
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "Line":
            fig = eda.line_plot(df, x, y)
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "Heatmap":
            fig = eda.heatmap_corr(df)
            st.plotly_chart(fig, use_container_width=True)
        elif chart_type == "Pair Plot":
            fig = eda.pair_plot(df, cols if cols else None)
            st.plotly_chart(fig, use_container_width=True)
