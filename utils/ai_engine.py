"""AI engine wrapper supporting OpenAI provider for InsightIQ.

Provides dataset-aware prompts for summaries, insights, and question-answering.
"""
import os
import json
from typing import Dict, Any
import pandas as pd
from dotenv import load_dotenv
import streamlit as st

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - handled at runtime
    OpenAI = None

load_dotenv()

AI_PROVIDER = os.getenv("AI_PROVIDER", "openai")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")


def _get_api_key() -> str | None:
    for key in [
        os.getenv("OPENAI_API_KEY"),
        os.getenv("OPENAI_APIKEY"),
    ]:
        if key:
            return str(key)

    try:
        secrets = st.secrets
    except Exception:
        secrets = {}

    if isinstance(secrets, dict):
        for key in [secrets.get("OPENAI_API_KEY"), secrets.get("OPENAI_APIKEY")]:
            if key:
                return str(key)

    return None


OPENAI_API_KEY = _get_api_key()


def _prepare_context(df: pd.DataFrame, max_rows: int = 10) -> str:
    # schema
    schema = "\n".join([f"- {c}: {str(t)}" for c, t in df.dtypes.astype(str).items()])
    sample = df.head(max_rows).to_dict(orient="records")
    stats = df.describe(include='all').to_dict()
    ctx = {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "schema": schema,
        "sample": sample,
        "stats": stats,
    }
    return json.dumps(ctx, default=str)


def _create_openai_client():
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Add openai to requirements and install.")

    api_key = _get_api_key()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured. Set it in your environment, .env file, or Streamlit secrets.")

    return OpenAI(api_key=api_key)


def _call_openai(messages: list, max_tokens: int = 512) -> str:
    client = _create_openai_client()
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()


def summarize_dataset(df: pd.DataFrame) -> str:
    ctx = _prepare_context(df)
    messages = [
        {"role": "system", "content": "You are an expert data analyst. Provide concise, actionable summaries and insights."},
        {"role": "user", "content": f"Provide an executive summary for this dataset. Context JSON: {ctx}. Keep response under 300 words."}
    ]
    if AI_PROVIDER == "openai":
        return _call_openai(messages)
    else:
        raise NotImplementedError("Only OpenAI provider is implemented currently.")


def generate_insights(df: pd.DataFrame) -> str:
    ctx = _prepare_context(df)
    messages = [
        {"role": "system", "content": "You are a senior data scientist producing business insights."},
        {"role": "user", "content": f"Given dataset context JSON: {ctx}, list top 6 business insights, hidden patterns, potential risks, and clear recommendations. Use plain English."}
    ]
    if AI_PROVIDER == "openai":
        return _call_openai(messages, max_tokens=800)
    else:
        raise NotImplementedError("Only OpenAI provider is implemented currently.")


def answer_question(df: pd.DataFrame, question: str) -> str:
    # Build prompt with schema and short sample
    ctx = _prepare_context(df, max_rows=5)
    messages = [
        {"role": "system", "content": "You are an expert data analyst. Answer questions using the dataset context provided. When possible, provide exact figures and the steps to reproduce the calculation in pandas."},
        {"role": "user", "content": f"Dataset context JSON: {ctx}.\nQuestion: {question}\nProvide a concise answer and, if numeric, show the calculation steps or a pandas snippet to compute it."}
    ]
    if AI_PROVIDER == "openai":
        return _call_openai(messages, max_tokens=600)
    else:
        raise NotImplementedError("Only OpenAI provider is implemented currently.")
