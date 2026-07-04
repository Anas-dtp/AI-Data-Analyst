"""Data quality checks and scoring for InsightIQ.

Computes missing/duplicate/outlier metrics and produces a quality score 0-100
with a breakdown to show contributors to poor quality.
"""
from typing import Dict, Any
import pandas as pd
import numpy as np


def _outlier_fraction_iqr(s: pd.Series) -> float:
    if s.dropna().empty or not pd.api.types.is_numeric_dtype(s):
        return 0.0
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return 0.0
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outliers = s[(s < lower) | (s > upper)]
    return float(len(outliers)) / float(len(s.dropna()))


def _outlier_fraction_zscore(s: pd.Series, thresh: float = 3.0) -> float:
    if s.dropna().empty or not pd.api.types.is_numeric_dtype(s):
        return 0.0
    z = (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) != 0 else 1)
    outliers = s[np.abs(z) > thresh]
    return float(len(outliers)) / float(len(s.dropna()))


def compute_quality(df: pd.DataFrame) -> Dict[str, Any]:
    rows, cols = df.shape
    total_cells = rows * cols if rows * cols > 0 else 1

    missing = int(df.isnull().sum().sum())
    missing_pct = missing / total_cells

    duplicates = int(df.duplicated().sum())
    duplicates_pct = duplicates / rows if rows > 0 else 0.0

    # outlier: average fraction across numeric columns using IQR
    num_cols = df.select_dtypes(include=["number"]).columns
    outlier_fracs = []
    for c in num_cols:
        s = df[c]
        f1 = _outlier_fraction_iqr(s)
        f2 = _outlier_fraction_zscore(s)
        outlier_fracs.append(max(f1, f2))
    outlier_pct = float(np.mean(outlier_fracs)) if outlier_fracs else 0.0

    # wrong datatypes: columns inferred as object but majority numeric strings?
    wrong_dtype_cols = []
    for c in df.columns:
        if df[c].dtype == object:
            # try coercion
            coerced = pd.to_numeric(df[c], errors="coerce")
            non_null = coerced.notnull().sum()
            if non_null / max(1, len(df[c].dropna())) > 0.8:
                wrong_dtype_cols.append(c)

    wrong_dtype_count = len(wrong_dtype_cols)

    # inconsistent columns: columns with mixed types
    inconsistent = 0
    for c in df.columns:
        if df[c].map(type).nunique() > 2:
            inconsistent += 1

    # scoring weights
    score = 100.0
    # missing values heavy penalty
    score -= missing_pct * 50
    # duplicates moderate penalty
    score -= duplicates_pct * 25
    # outliers moderate penalty
    score -= outlier_pct * 15
    # wrong dtype penalty
    score -= (wrong_dtype_count / max(1, len(df.columns))) * 10
    # inconsistent columns penalty
    score -= (inconsistent / max(1, len(df.columns))) * 10

    score = max(0.0, min(100.0, score))

    breakdown = {
        "missing_count": missing,
        "missing_pct": missing_pct,
        "duplicates": duplicates,
        "duplicates_pct": duplicates_pct,
        "outlier_pct": outlier_pct,
        "wrong_dtype_cols": wrong_dtype_cols,
        "inconsistent_columns": inconsistent,
    }

    return {"score": round(score, 2), "breakdown": breakdown}
