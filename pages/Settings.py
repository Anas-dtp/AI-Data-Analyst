import os
from pathlib import Path
import streamlit as st


def _read_existing_key() -> str:
    return os.getenv("OPENAI_API_KEY", "") or ""


def _write_env_key(key: str) -> None:
    env_path = Path(".env")
    if env_path.exists():
        existing = env_path.read_text(encoding="utf-8")
    else:
        existing = ""

    lines = []
    found = False
    for line in existing.splitlines():
        if line.startswith("OPENAI_API_KEY="):
            lines.append(f"OPENAI_API_KEY={key}")
            found = True
        else:
            lines.append(line)

    if not found:
        lines.append(f"OPENAI_API_KEY={key}")

    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    st.markdown("## Settings")
    st.info("Use this page to store your OpenAI key for the AI features.")

    current_key = _read_existing_key()
    api_key = st.text_input(
        "OpenAI API key",
        value=current_key,
        type="password",
        help="The key will be saved to the local .env file and used for this session.",
    )

    if st.button("Save API Key"):
        if api_key.strip():
            os.environ["OPENAI_API_KEY"] = api_key.strip()
            _write_env_key(api_key.strip())
            st.success("OpenAI API key saved for this session and written to .env")
        else:
            st.warning("Please enter a valid API key.")

    st.markdown("---")
    st.markdown("### Notes")
    st.write("- The key is read by the AI engine when you use Ask AI or AI Insights.")
    st.write("- If you prefer Streamlit secrets, you can also place the key in .streamlit/secrets.toml.")
