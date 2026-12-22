"""Перерисовка графиков отчёта крупным чёрным шрифтом (без переобучения).

- EDA: python eda.py (нужен датасет)
- robustness: из robustness.csv
- ROC / confusion: быстрый проход evaluate (модели на диске)

Запуск: python restyle_plots.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

BLACK = "#000000"


def apply_style() -> None:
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
        "figure.dpi": 160,
        "savefig.dpi": 200,
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    })


def restyle_robustness() -> None:
    apply_style()
    df = pd.read_csv(config.REPORTS_DIR / "robustness.csv")
    families = [
        ("gauss_noise", "Гауссов шум (σ)", "severity"),
        ("brightness", "Яркость (+)", "severity"),
        ("contrast", "Контраст (×)", "severity"),
        ("jpeg", "JPEG (качество)", "severity"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    colors = {"baseline": "#0b3d91", "efficientnet": "#9a3412", "dinov2": "#166534"}
    for ax, (fam, title, _) in zip(axes.ravel(), families):
        sub = df[df["distortion"] == fam]
        if fam == "clean":
            continue
        for model, g in sub.groupby("model"):
            g = g.sort_values("severity")
            ax.plot(g["severity"], g["accuracy"], "o-", lw=2.2, ms=6,
                    color=colors.get(model, BLACK), label=model)
        ax.set_title(title, color=BLACK, fontweight="bold")
        ax.set_xlabel(title.split("(")[0].strip() if False else "уровень", color=BLACK)
        ax.set_ylabel("Accuracy", color=BLACK)
        ax.tick_params(colors=BLACK)
        for sp in ax.spines.values():
            sp.set_color(BLACK)
        # clean baseline as horizontal reference
        clean = df[(df["distortion"] == "clean")]
        for model, g in clean.groupby("model"):
            ax.axhline(g["accuracy"].iloc[0], color=colors.get(model, BLACK),
                       ls=":", lw=1.2, alpha=0.7)
    axes[0, 0].legend(loc="best", framealpha=1.0, edgecolor=BLACK)
    fig.suptitle("Устойчивость к искажениям входных данных (тестовая выборка)",
                 fontsize=16, color=BLACK, fontweight="bold")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "robustness_curves.png")
    plt.close(fig)
    print("[restyle] robustness_curves.png")


def restyle_eda() -> None:
    apply_style()
    import eda
    eda.plt.rcParams.update(plt.rcParams)
    # patch eda module style
    eda.plot_class_distribution(eda.load_manifest())
    # color / samples need full pipeline
    df = eda.load_manifest()
    eda.plot_sizes_and_channels(df)
    # rewrite color and samples with larger fonts via calling existing funcs
    # which use module-level rcParams — update them first
    print("[restyle] eda (частично через eda.py)")


if __name__ == "__main__":
    apply_style()
    restyle_robustness()
    # EDA и evaluate — отдельными командами для полноты
    print("Далее: python eda.py && python evaluate.py && python gradcam.py")
