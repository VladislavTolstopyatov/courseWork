"""Единый стиль графиков для отчёта: крупный чёрный шрифт."""
from __future__ import annotations

import matplotlib.pyplot as plt

BLACK = "#000000"


def apply_report_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 14,
        "axes.labelsize": 15,
        "axes.titlesize": 16,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 12,
        "axes.labelcolor": BLACK,
        "axes.edgecolor": BLACK,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "text.color": BLACK,
        "axes.titlecolor": BLACK,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.color": "#999999",
        "figure.dpi": 160,
        "savefig.dpi": 200,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    })


def style_axes(ax) -> None:
    ax.tick_params(colors=BLACK, labelsize=13)
    for sp in ax.spines.values():
        sp.set_color(BLACK)