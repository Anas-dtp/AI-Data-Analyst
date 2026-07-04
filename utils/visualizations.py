"""Higher-level visualization helpers and templates for InsightIQ.

Provides grouped bar, stacked bar, time series, and top-k generators
that build on `plotly.express` and `plotly.graph_objects`.
"""
from typing import Optional, List
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def grouped_bar(df: pd.DataFrame, x: str, y: str, color: str, aggfunc: str = "sum") -> go.Figure:
    agg = df.groupby([x, color])[y].agg(aggfunc).reset_index()
    fig = px.bar(agg, x=x, y=y, color=color, barmode="group", template="plotly_dark")
    fig.update_layout(title=f"{y} by {x} grouped by {color}")
    return fig


def stacked_bar(df: pd.DataFrame, x: str, y: str, color: str, aggfunc: str = "sum") -> go.Figure:
    agg = df.groupby([x, color])[y].agg(aggfunc).reset_index()
    fig = px.bar(agg, x=x, y=y, color=color, barmode="stack", template="plotly_dark")
    fig.update_layout(title=f"Stacked {y} by {x} and {color}")
    return fig


def time_series(df: pd.DataFrame, time_col: str, value_col: str, freq: Optional[str] = None, aggfunc: str = "sum") -> go.Figure:
    tmp = df.copy()
    tmp[time_col] = pd.to_datetime(tmp[time_col], errors="coerce")
    if freq:
        tmp = tmp.set_index(time_col).resample(freq)[value_col].agg(aggfunc).reset_index()
    fig = px.line(tmp, x=time_col, y=value_col, template="plotly_dark")
    fig.update_layout(title=f"{value_col} over {time_col}")
    return fig


def top_k_bar(df: pd.DataFrame, column: str, k: int = 10) -> go.Figure:
    vc = df[column].value_counts().nlargest(k).reset_index()
    vc.columns = [column, "count"]
    fig = px.bar(vc, x=column, y="count", template="plotly_dark")
    fig.update_layout(title=f"Top {k} values — {column}")
    return fig


def stacked_area(df: pd.DataFrame, x: str, y: str, color: str, aggfunc: str = "sum") -> go.Figure:
    agg = df.groupby([x, color])[y].agg(aggfunc).reset_index()
    fig = px.area(agg, x=x, y=y, color=color, template="plotly_dark")
    fig.update_layout(title=f"Area {y} by {x} and {color}")
    return fig
