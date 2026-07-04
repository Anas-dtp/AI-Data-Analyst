import streamlit as st
from utils import ai_engine


def main():
    st.markdown("## Ask AI")

    if "df" not in st.session_state:
        st.info("No dataset loaded. Go to Upload to add a dataset.")
        return

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    question = st.text_input("Ask a question about the dataset")
    if st.button("Ask") and question:
        with st.spinner("Querying AI..."):
            try:
                answer = ai_engine.answer_question(st.session_state["df"], question)
                st.session_state["chat_history"].append({"q": question, "a": answer})
            except Exception as e:
                st.error(f"AI error: {e}")

    if st.session_state["chat_history"]:
        for item in st.session_state["chat_history"][::-1]:
            st.markdown(f"**Q:** {item['q']}")
            st.markdown(f"**A:** {item['a']}")

    st.markdown("---")
    st.markdown("**Tip**: Ask numeric questions like 'What is the average price?' or exploratory questions like 'Which segment has the highest conversion?'")
