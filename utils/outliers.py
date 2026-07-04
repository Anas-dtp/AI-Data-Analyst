"""Outlier detection utilities for InsightIQ.

Implements IQR, Z-score, and IsolationForest detectors and simple visual helpers.
"""
from typing import Tuple, List, Optional, Dict
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest


def iqr_outlier_mask(s: pd.Series, k: float = 1.5) -> pd.Series:
    """Return boolean mask where True indicates an outlier by IQR rule."""
    s_clean = s.dropna()
    if s_clean.empty or not pd.api.types.is_numeric_dtype(s):
        return pd.Series([False] * len(s), index=s.index)
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return (s < lower) | (s > upper)


def zscore_outlier_mask(s: pd.Series, thresh: float = 3.0) -> pd.Series:
    """Return boolean mask where True indicates |z| > thresh."""
    if s.dropna().empty or not pd.api.types.is_numeric_dtype(s):
        return pd.Series([False] * len(s), index=s.index)
    mu = s.mean()
    sigma = s.std(ddof=0) if s.std(ddof=0) != 0 else 1.0
    z = (s - mu) / sigma
    return z.abs() > thresh


def isolation_forest_outliers(df: pd.DataFrame, columns: Optional[List[str]] = None, contamination: float = 0.05, random_state: int = 42) -> Tuple[pd.Series, pd.Series]:
    """Use IsolationForest to detect outliers across selected columns.

    Returns a tuple (is_outlier_mask, scores) where mask is boolean Series and
    scores are anomaly scores (the lower, the more abnormal).
    """
    cols = columns or df.select_dtypes(include=["number"]).columns.tolist()
    if not cols:
        # nothing to do
        return pd.Series([False] * len(df), index=df.index), pd.Series([0.0] * len(df), index=df.index)

    X = df[cols].fillna(0.0).values
    iso = IsolationForest(contamination=contamination, random_state=random_state)
    preds = iso.fit_predict(X)
    scores = iso.score_samples(X)
    mask = pd.Series(preds == -1, index=df.index)
    score_series = pd.Series(scores, index=df.index)
    return mask, score_series


def outlier_summary(df: pd.DataFrame, method: str = "iqr", columns: Optional[List[str]] = None, **kwargs) -> Dict[str, float]:
    """Return fraction of outliers per numeric column using chosen method."""
    num_cols = columns or df.select_dtypes(include=["number"]).columns.tolist()
    res = {}
    for c in num_cols:
        s = df[c]
        if method == "iqr":
            mask = iqr_outlier_mask(s, k=kwargs.get("k", 1.5))
        elif method == "zscore":
            mask = zscore_outlier_mask(s, thresh=kwargs.get("thresh", 3.0))
        else:
            # fallback to zscore
            mask = zscore_outlier_mask(s, thresh=kwargs.get("thresh", 3.0))
        res[c] = float(mask.sum()) / float(len(s.dropna())) if len(s.dropna()) > 0 else 0.0
    return res


def plot_outliers_scatter(df: pd.DataFrame, x: str, y: str, outlier_mask: Optional[pd.Series] = None) -> px.scatter:
    df_plot = df[[x, y]].copy()
    df_plot = df_plot.dropna()
    if outlier_mask is not None:
        df_plot = df_plot.assign(outlier=outlier_mask.reindex(df_plot.index).fillna(False))
    else:
        df_plot = df_plot.assign(outlier=False)
    fig = px.scatter(df_plot, x=x, y=y, color=df_plot["outlier"].map({True: "Outlier", False: "Inlier"}), template="plotly_dark")
    fig.update_layout(title=f"Outliers — {y} vs {x}")
    return fig


def box_with_outliers(df: pd.DataFrame, column: str, outlier_mask: Optional[pd.Series] = None) -> px.box:
    df_plot = df[[column]].copy()
    df_plot = df_plot.dropna()
    if outlier_mask is not None:
        df_plot = df_plot.assign(outlier=outlier_mask.reindex(df_plot.index).fillna(False))
    else:
        df_plot = df_plot.assign(outlier=False)
    fig = px.box(df_plot, y=column, color="outlier", template="plotly_dark")
    fig.update_layout(title=f"Boxplot with Outliers — {column}")
    return fig
