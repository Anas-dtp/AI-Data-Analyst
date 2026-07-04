import streamlit as st
import pandas as pd
from utils.loader import read_dataset
from utils.cleaner import profile, drop_duplicates, drop_columns, fill_missing, convert_dtype, normalize, standardize, one_hot_encode, label_encode


def render_dataset_info(meta: dict):
    cols = st.columns(4)
    cols[0].metric("Rows", meta.get("rows"))
    cols[1].metric("Columns", meta.get("cols"))
    cols[2].metric("Memory (bytes)", meta.get("memory_usage"))
    cols[3].metric("Missing Cells", meta.get("missing_count") if "missing_count" in meta else sum(meta.get("missing", {}).values()))


def main():
    st.markdown("## Upload Dataset")
    uploaded = st.file_uploader("Upload CSV / Excel / JSON", type=["csv", "xlsx", "xls", "json"], accept_multiple_files=False)

    if uploaded is None:
        st.info("Upload a file to get started. Supported: CSV, Excel, JSON")
        return

    try:
        df, meta = read_dataset(uploaded)
    except Exception as e:
        st.error(f"Failed to read dataset: {e}")
        return

    # store in session
    st.session_state["df"] = df

    profile_info = profile(df)

    st.markdown("### Dataset Summary")
    render_dataset_info({**meta, **profile_info})

    with st.expander("Column Types & Missing Values"):
        st.dataframe(pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isnull().sum()}))

    st.markdown("### Preview")
    st.dataframe(df.head(200))

    st.sidebar.markdown("## Cleaning Actions")
    if st.sidebar.button("Drop duplicate rows"):
        df = drop_duplicates(df)
        st.session_state["df"] = df
        st.success("Dropped duplicate rows")

    cols = st.sidebar.multiselect("Drop columns", options=list(df.columns))
    if st.sidebar.button("Apply drop columns") and cols:
        df = drop_columns(df, cols)
        st.session_state["df"] = df
        st.success(f"Dropped {len(cols)} columns")

    st.sidebar.markdown("### Fill missing")
    fill_strategy = st.sidebar.selectbox("Strategy", ["mean", "median", "mode", "constant"])
    fill_columns = st.sidebar.multiselect("Columns to fill (empty = all)", options=list(df.columns))
    if st.sidebar.button("Apply fill"):
        df = fill_missing(df, strategy=fill_strategy, columns=fill_columns if fill_columns else None)
        st.session_state["df"] = df
        st.success("Filled missing values")

    st.sidebar.markdown("### Convert dtype")
    conv_col = st.sidebar.selectbox("Column", options=[None] + list(df.columns))
    conv_type = st.sidebar.selectbox("Type", ["int", "float", "str", "datetime"]) 
    if st.sidebar.button("Convert") and conv_col:
        if conv_type == "datetime":
            df[conv_col] = pd.to_datetime(df[conv_col], errors="coerce")
        else:
            df = convert_dtype(df, conv_col, conv_type)
        st.session_state["df"] = df
        st.success(f"Converted {conv_col} to {conv_type}")

    st.sidebar.markdown("### Scaling / Encoding")
    scale_cols = st.sidebar.multiselect("Columns to scale", options=list(df.select_dtypes(include=["number"]).columns))
    if st.sidebar.button("Normalize") and scale_cols:
        df = normalize(df, scale_cols)
        st.session_state["df"] = df
        st.success("Normalized selected columns")
    if st.sidebar.button("Standardize") and scale_cols:
        df = standardize(df, scale_cols)
        st.session_state["df"] = df
        st.success("Standardized selected columns")

    ohe_cols = st.sidebar.multiselect("One-hot encode columns", options=list(df.select_dtypes(include=["object", "category"]).columns))
    if st.sidebar.button("One-hot encode") and ohe_cols:
        df = one_hot_encode(df, ohe_cols)
        st.session_state["df"] = df
        st.success("Applied one-hot encoding")

    le_col = st.sidebar.selectbox("Label encode column", options=[None] + list(df.select_dtypes(include=["object", "category"]).columns))
    if st.sidebar.button("Label encode") and le_col:
        df = label_encode(df, le_col)
        st.session_state["df"] = df
        st.success("Applied label encoding")

    st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), file_name="insightiq_dataset.csv")
