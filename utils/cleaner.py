import pandas as pd
from typing import Tuple, List
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder


def profile(df: pd.DataFrame) -> dict:
    return {
        "rows": df.shape[0],
        "cols": df.shape[1],
        "memory_usage": int(df.memory_usage(deep=True).sum()),
        "missing_count": int(df.isnull().sum().sum()),
        "missing_per_column": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "duplicates": int(df.duplicated().sum()),
    }


def drop_duplicates(df: pd.DataFrame, keep: str = "first") -> pd.DataFrame:
    return df.drop_duplicates(keep=keep)


def drop_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    return df.drop(columns=columns, errors="ignore")


def fill_missing(df: pd.DataFrame, strategy: str = "mean", columns: List[str] = None) -> pd.DataFrame:
    cols = columns or df.columns.tolist()
    out = df.copy()
    for c in cols:
        if strategy == "mean":
            if pd.api.types.is_numeric_dtype(out[c]):
                out[c] = out[c].fillna(out[c].mean())
        elif strategy == "median":
            if pd.api.types.is_numeric_dtype(out[c]):
                out[c] = out[c].fillna(out[c].median())
        elif strategy == "mode":
            out[c] = out[c].fillna(out[c].mode().iloc[0] if not out[c].mode().empty else out[c])
        elif strategy == "constant":
            out[c] = out[c].fillna(0)
    return out


def convert_dtype(df: pd.DataFrame, column: str, dtype: str) -> pd.DataFrame:
    out = df.copy()
    try:
        out[column] = out[column].astype(dtype)
    except Exception:
        out[column] = pd.to_numeric(out[column], errors="coerce") if dtype in ["int", "float"] else out[column]
    return out


def normalize(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    out = df.copy()
    scaler = MinMaxScaler()
    out[columns] = scaler.fit_transform(out[columns])
    return out


def standardize(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    out = df.copy()
    scaler = StandardScaler()
    out[columns] = scaler.fit_transform(out[columns])
    return out


def one_hot_encode(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    return pd.get_dummies(df, columns=columns, dummy_na=False)


def label_encode(df: pd.DataFrame, column: str) -> pd.DataFrame:
    out = df.copy()
    le = LabelEncoder()
    out[column] = le.fit_transform(out[column].astype(str))
    return out
