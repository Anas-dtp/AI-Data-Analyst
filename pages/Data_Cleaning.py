import streamlit as st
import pandas as pd
from utils.cleaner import profile, drop_duplicates, drop_columns, fill_missing, convert_dtype, normalize, standardize, one_hot_encode, label_encode


def main():
    st.markdown("## Data Cleaning")

    if "df" not in st.session_state:
        st.info("No dataset loaded. Go to Upload to add a dataset.")
        return

    # initialize history
    if "df_history" not in st.session_state:
        st.session_state["df_history"] = [st.session_state["df"].copy()]
    if "cleaning_log" not in st.session_state:
        st.session_state["cleaning_log"] = []

    df = st.session_state["df"]

    st.markdown("### Current Profile")
    p = profile(df)
    st.write(p)

    with st.expander("Preview"):
        st.dataframe(df.head(200))

    st.markdown("### Cleaning Actions")
    cols1, cols2 = st.columns(2)

    if cols1.button("Drop duplicate rows"):
        st.session_state["df_history"].append(df.copy())
        df = drop_duplicates(df)
        st.session_state["df"] = df
        st.session_state["cleaning_log"].append("Dropped duplicate rows")
        st.success("Dropped duplicates")

    drop_cols = cols2.multiselect("Drop columns", options=list(df.columns))
    if cols2.button("Apply drop columns") and drop_cols:
        st.session_state["df_history"].append(df.copy())
        df = drop_columns(df, drop_cols)
        st.session_state["df"] = df
        st.session_state["cleaning_log"].append(f"Dropped columns: {drop_cols}")
        st.success(f"Dropped {len(drop_cols)} columns")

    st.markdown("---")
    cols3, cols4 = st.columns(2)
    fill_strategy = cols3.selectbox("Fill strategy", ["mean", "median", "mode", "constant"])
    fill_columns = cols4.multiselect("Columns to fill (empty = all)", options=list(df.columns))
    if cols3.button("Fill missing"):
        st.session_state["df_history"].append(df.copy())
        df = fill_missing(df, strategy=fill_strategy, columns=fill_columns if fill_columns else None)
        st.session_state["df"] = df
        st.session_state["cleaning_log"].append(f"Filled missing: {fill_strategy} on {fill_columns or 'all'}")
        st.success("Filled missing values")

    st.markdown("---")
    col_to_conv = st.selectbox("Convert dtype column", options=[None] + list(df.columns))
    conv_type = st.selectbox("To type", ["int", "float", "str", "datetime"]) 
    if st.button("Convert dtype") and col_to_conv:
        st.session_state["df_history"].append(df.copy())
        if conv_type == "datetime":
            df[col_to_conv] = pd.to_datetime(df[col_to_conv], errors="coerce")
        else:
            df = convert_dtype(df, col_to_conv, conv_type)
        st.session_state["df"] = df
        st.session_state["cleaning_log"].append(f"Converted {col_to_conv} to {conv_type}")
        st.success(f"Converted {col_to_conv}")

    st.markdown("---")
    num_cols = list(df.select_dtypes(include=["number"]).columns)
    scale_cols = st.multiselect("Scale columns", options=num_cols)
    if st.button("Normalize") and scale_cols:
        st.session_state["df_history"].append(df.copy())
        df = normalize(df, scale_cols)
        st.session_state["df"] = df
        st.session_state["cleaning_log"].append(f"Normalized columns: {scale_cols}")
        st.success("Normalized selected columns")
    if st.button("Standardize") and scale_cols:
        st.session_state["df_history"].append(df.copy())
        df = standardize(df, scale_cols)
        st.session_state["df"] = df
        st.session_state["cleaning_log"].append(f"Standardized columns: {scale_cols}")
        st.success("Standardized selected columns")

    st.markdown("---")
    cat_cols = list(df.select_dtypes(include=["object", "category"]).columns)
    ohe_cols = st.multiselect("One-hot encode", options=cat_cols)
    if st.button("One-hot encode") and ohe_cols:
        st.session_state["df_history"].append(df.copy())
        df = one_hot_encode(df, ohe_cols)
        st.session_state["df"] = df
        st.session_state["cleaning_log"].append(f"One-hot encoded: {ohe_cols}")
        st.success("Applied one-hot encoding")

    le_col = st.selectbox("Label encode column", options=[None] + cat_cols)
    if st.button("Label encode") and le_col:
        st.session_state["df_history"].append(df.copy())
        df = label_encode(df, le_col)
        st.session_state["df"] = df
        st.session_state["cleaning_log"].append(f"Label encoded: {le_col}")
        st.success("Applied label encoding")

    st.markdown("---")
    if st.button("Undo last action"):
        if len(st.session_state["df_history"]) > 1:
            st.session_state["df_history"].pop()
            st.session_state["df"] = st.session_state["df_history"][-1].copy()
            if st.session_state["cleaning_log"]:
                st.session_state["cleaning_log"].pop()
            st.success("Reverted last action")
        else:
            st.info("No actions to undo")

    st.markdown("### Cleaning Log")
    for i, e in enumerate(st.session_state["cleaning_log"][::-1], 1):
        st.write(f"{i}. {e}")

    st.download_button("Download cleaned CSV", st.session_state["df"].to_csv(index=False).encode("utf-8"), file_name="insightiq_cleaned.csv")
