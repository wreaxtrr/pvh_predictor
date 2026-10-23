"""Единое оформление графиков для ноутбуков и отчёта (plotly).

Цвета рядов идут в фиксированном порядке (палитра проверена на различимость при дальтонизме);
подписи на концах линий дублируют легенду, чтобы ряд опознавался не только по цвету.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e9e8e4", "#fcfcfb"
UP, DOWN, NEUTRAL = SERIES[0], SERIES[1], "#d6d5d0"
DIVERGING = [[0, SERIES[1]], [0.5, "#f0efec"], [1, SERIES[0]]]
SEQUENTIAL = [[0, "#f0efec"], [0.02, "#cde2fb"], [1, "#104281"]]

NAMES = {  # короткие подписи ключевых рядов выдачи 2026 года
    "S004": "SG-5 DAP Достык (цель)", "S079": "SG-3 DAP Достык", "S081": "SG-5 DAP Москва",
    "S082": "SG-5 CFR СПб", "S024": "K-67 EXW Нанкин", "S015": "K-67 CFR Шанхай",
    "S008": "K-57 FD Чешир (Европа)", "S020": "K-67 FOB Техас", "S038": "Этилен CFR Шанхай",
    "S002": "Нафта FOB Роттердам", "S003": "Brent (5-дн. среднее)",
}


def setup(renderer: str = "plotly_mimetype+notebook_connected") -> None:
    pio.templates["pvh"] = go.layout.Template(layout=dict(
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", size=13, color=INK),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=SERIES,
        title=dict(font=dict(size=16), x=0, xanchor="left"),
        xaxis=dict(gridcolor=GRID, linecolor=MUTED, zeroline=False, tickfont=dict(color=INK2)),
        yaxis=dict(gridcolor=GRID, linecolor=MUTED, zeroline=False, tickfont=dict(color=INK2)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=INK2)),
        hovermode="x unified", margin=dict(l=60, r=110, t=70, b=40), height=440,
    ))
    pio.templates.default = "pvh"
    pio.renderers.default = renderer


def nm(sid: str) -> str:
    return NAMES.get(sid, sid)


def end_labels(fig, df: pd.DataFrame, row=None, col=None, min_gap: float = 0.05, names=None) -> None:
    """Подписи на концах линий, раздвинутые по вертикали, чтобы не наезжали; ось X — по данным."""
    ends = [(c, df[c].dropna()) for c in df.columns if df[c].notna().any()]
    ends = sorted(((c, s.index[-1], s.iloc[-1]) for c, s in ends), key=lambda t: t[2])
    lo, hi = np.nanmin(df.values), np.nanmax(df.values)
    gap, placed = min_gap * (hi - lo), []
    for _, _, v in ends:
        placed.append(max(v, placed[-1] + gap) if placed else v)
    for (c, x, _), yy in zip(ends, placed):
        fig.add_annotation(x=x, y=yy, text=(names or {}).get(c, nm(c)), showarrow=False,
                           xanchor="left", xshift=6, font=dict(size=11, color=INK2), row=row, col=col)
    x0, x1 = df.index.min(), df.index.max()
    fig.update_xaxes(range=[x0, x1 + (x1 - x0) * 0.01], row=row, col=col)
