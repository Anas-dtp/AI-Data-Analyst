"""Statistical analysis helpers for InsightIQ.

Provides functions to compute descriptive statistics per-column and dataset-level
metrics such as correlation and covariance.
"""
from typing import Dict, Any
import pandas as pd


def column_stats(df: pd.DataFrame, column: str) -> Dict[str, Any]:
    s = df[column]
    res = {}
    if s.dropna().empty:
        return {"note": "No non-null values"}

    res["count"] = int(s.count())
    try:
        res["mean"] = float(s.mean())
        res["median"] = float(s.median())
        res["mode"] = s.mode().tolist()
        res["variance"] = float(s.var())
        res["std"] = float(s.std())
        res["min"] = float(s.min())
        res["max"] = float(s.max())
        res["25%"] = float(s.quantile(0.25))
        res["50%"] = float(s.quantile(0.5))
        res["75%"] = float(s.quantile(0.75))
        res["skewness"] = float(s.skew())
        res["kurtosis"] = float(s.kurt())
        res["percentiles"] = {p: float(s.quantile(p / 100.0)) for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]}
    except Exception:
        # Non-numeric handling
        res["unique"] = int(s.nunique(dropna=True))
        res["top_values"] = s.value_counts().nlargest(10).to_dict()
    return res


def dataset_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    numeric = df.select_dtypes(include=["number"])
    stats = {
        "num_rows": int(df.shape[0]),
        "num_cols": int(df.shape[1]),
        "numeric_cols": numeric.columns.tolist(),
        "correlation": numeric.corr(),
        "covariance": numeric.cov(),
    }
    return stats
