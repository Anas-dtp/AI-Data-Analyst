"""Exploratory Data Analysis helpers using Plotly.

Provides functions to create interactive Plotly figures for histograms,
boxplots, scatter, violin, heatmaps, pair plots, and distributions.
"""
from typing import List, Optional, Tuple
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def hist_plot(df: pd.DataFrame, column: str, bins: Optional[int] = 30) -> go.Figure:
    fig = px.histogram(df, x=column, nbins=bins, marginal="rug", template="plotly_dark")
    fig.update_layout(title=f"Histogram — {column}")
    return fig


def box_plot(df: pd.DataFrame, column: str, by: Optional[str] = None) -> go.Figure:
    if by:
        fig = px.box(df, x=by, y=column, template="plotly_dark")
    else:
        fig = px.box(df, y=column, template="plotly_dark")
    fig.update_layout(title=f"Box Plot — {column}")
    return fig


def scatter_plot(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None) -> go.Figure:
    try:
        fig = px.scatter(df, x=x, y=y, color=color, trendline="ols", template="plotly_dark")
    except Exception:
        numeric_cols = [c for c in [x, y] if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if len(numeric_cols) == 2:
            safe_df = df[numeric_cols].dropna()
            fig = px.scatter(safe_df, x=numeric_cols[0], y=numeric_cols[1], template="plotly_dark")
        else:
            safe_df = df[[x, y]].dropna()
            fig = px.scatter(safe_df, x=x, y=y, template="plotly_dark")
    fig.update_layout(title=f"Scatter — {y} vs {x}")
    return fig


def violin_plot(df: pd.DataFrame, column: str, by: Optional[str] = None) -> go.Figure:
    if by:
        fig = px.violin(df, x=by, y=column, box=True, points="outliers", template="plotly_dark")
    else:
        fig = px.violin(df, y=column, box=True, points="outliers", template="plotly_dark")
    fig.update_layout(title=f"Violin Plot — {column}")
    return fig


def bar_plot(df: pd.DataFrame, column: str, top_n: int = 20) -> go.Figure:
    vc = df[column].value_counts().nlargest(top_n).reset_index()
    vc.columns = [column, "count"]
    fig = px.bar(vc, x=column, y="count", template="plotly_dark")
    fig.update_layout(title=f"Top {top_n} — {column}")
    return fig


def line_plot(df: pd.DataFrame, x: str, y: str) -> go.Figure:
    try:
        fig = px.line(df, x=x, y=y, template="plotly_dark")
    except Exception:
        safe_df = df[[x, y]].dropna()
        fig = px.line(safe_df, x=x, y=y, template="plotly_dark")
    fig.update_layout(title=f"Line — {y} over {x}")
    return fig


def heatmap_corr(df: pd.DataFrame, numeric_only: bool = True) -> go.Figure:
    if numeric_only:
        data = df.select_dtypes(include=["number"])
        if data.empty:
            data = pd.DataFrame(index=df.index)
        else:
            data = data.corr()
    else:
        data = df.corr(numeric_only=True)
    fig = px.imshow(data, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, template="plotly_dark")
    fig.update_layout(title="Correlation Matrix")
    return fig


def pair_plot(df: pd.DataFrame, columns: Optional[List[str]] = None) -> go.Figure:
    cols = columns or df.select_dtypes(include=["number"]).columns.tolist()
    # use scatter_matrix from plotly express
    fig = px.scatter_matrix(df, dimensions=cols, template="plotly_dark", height=800)
    fig.update_layout(title="Pair Plot (Scatter Matrix)")
    return fig


def distribution_plot(df: pd.DataFrame, column: str, bins: int = 50) -> go.Figure:
    try:
        fig = px.histogram(df, x=column, nbins=bins, marginal="box", template="plotly_dark")
    except Exception:
        safe_df = df[[column]].dropna()
        fig = px.histogram(safe_df, x=column, nbins=bins, template="plotly_dark")
    fig.update_layout(title=f"Distribution — {column}")
    return fig


def correlation_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, go.Figure]:
    numeric = df.select_dtypes(include=["number"])
    if numeric.empty:
        corr = pd.DataFrame(index=df.index)
    else:
        corr = numeric.corr()
    fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, template="plotly_dark")
    fig.update_layout(title="Correlation Matrix")
    return corr, fig
