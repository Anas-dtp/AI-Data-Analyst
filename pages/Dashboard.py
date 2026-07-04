import streamlit as st
import pandas as pd


def main():
    st.markdown("## Dashboard")
    st.markdown("Welcome to InsightIQ — a production-style AI Data Analyst.")

    st.markdown("### Quick start")
    st.info("Use the Upload option in the left sidebar to select and load your dataset.")
    st.caption("If the sidebar is hidden, widen the browser window or click the hamburger menu to reveal it.")

    if "df" in st.session_state:
        df = st.session_state["df"]
        st.markdown("### Loaded dataset preview")
        st.dataframe(df.head(100))
    else:
        st.warning("No dataset loaded yet. Use the Upload option in the sidebar to add a dataset.")
