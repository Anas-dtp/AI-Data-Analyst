import streamlit as st
import importlib
from typing import Dict
from config import NAV_ITEMS

st.set_page_config(page_title="InsightIQ – AI Data Analyst", layout="wide", initial_sidebar_state="expanded")

try:
    with open("assets/css/style.css", "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except Exception:
    pass


def load_page(module_name: str):
    try:
        module = importlib.import_module(f"pages.{module_name}")
        return module
    except Exception as e:
        st.error(f"Failed to load page {module_name}: {e}")
        return None


def main():
    st.sidebar.image("assets/images/logo.svg", width=110)
    st.sidebar.markdown("### InsightIQ")
    choice = st.sidebar.radio("Navigation", list(NAV_ITEMS.keys()))

    module_name = NAV_ITEMS[choice]
    page = load_page(module_name)
    if page and hasattr(page, "main"):
        page.main()
    else:
        st.write("Page not implemented yet.")


if __name__ == "__main__":
    main()
