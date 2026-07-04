import streamlit as st
from utils import ai_engine


def main():
    st.markdown("## AI Insights")

    if "df" not in st.session_state:
        st.info("No dataset loaded. Go to Upload to add a dataset.")
        return

    df = st.session_state["df"]

    st.markdown("### Generate AI-driven insights")
    if st.button("Executive Summary"):
        with st.spinner("Generating executive summary..."):
            try:
                txt = ai_engine.summarize_dataset(df)
                st.markdown(txt)
            except Exception as e:
                st.error(f"AI error: {e}")

    if st.button("Business Insights & Recommendations"):
        with st.spinner("Generating insights..."):
            try:
                txt = ai_engine.generate_insights(df)
                st.markdown(txt)
            except Exception as e:
                st.error(f"AI error: {e}")

    st.markdown("---")
    st.markdown("**Notes**: Configure `OPENAI_API_KEY` in your environment or .env to use the AI features.")
