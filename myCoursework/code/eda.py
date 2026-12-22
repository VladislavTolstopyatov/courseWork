"""Разведочный анализ данных (EDA): графики и статистики -> reports/eda/.

Запуск: python eda.py
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

EDA_DIR = config.REPORTS_DIR / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 160, "font.size": 15,
    "axes.labelsize": 16, "axes.titlesize": 17,
    "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "axes.labelcolor": "#000000", "xtick.color": "#000000",
    "ytick.color": "#000000", "text.color": "#000000",
    "axes.titlecolor": "#000000", "axes.edgecolor": "#000000",
    "savefig.dpi": 220, "savefig.facecolor": "white",
})


def load_manifest() -> pd.DataFrame:
    return pd.read_csv(config.SPLITS_CSV)


# --------------------------------------------------------- распределение ---
def plot_class_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))
    counts = df["class"].value_counts().reindex(config.CLASSES)

    axes[0].bar(config.CLASSES, counts.values, color="#4c72b0")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 40, f"{v}\n({v / counts.sum() * 100:.1f}%)",
                     ha="center", fontsize=13, color="#000000", fontweight="bold")
    axes[0].set_title("По классам", fontsize=15, color="#000000", pad=10)
    axes[0].set_ylabel("число изображений")
    axes[0].set_ylim(0, counts.max() * 1.18)

    cross = (df.pivot_table(index="class", columns="split", values="filepath",
                            aggfunc="count", fill_value=0)
              .reindex(index=config.CLASSES))
    x = np.arange(len(config.CLASSES))
    w = 0.26
    for j, split in enumerate(["train", "val", "test"]):
        axes[1].bar(x + (j - 1) * w, cross[split], w, label=split)
    axes[1].set_xticks(x, config.CLASSES)
    axes[1].set_title("По выборкам", fontsize=15, color="#000000", pad=10)
    axes[1].set_ylabel("число изображений")
    axes[1].legend(framealpha=1.0, edgecolor="#000000")
    fig.suptitle("Распределение изображений", fontsize=16,
                 color="#000000", fontweight="bold")
    fig.tight_layout(pad=1.5, w_pad=2.4)
    fig.savefig(EDA_DIR / "class_distribution.png")
    plt.close(fig)


# ---------------------------------------------------------------- размеры ---
def plot_sizes_and_channels(df: pd.DataFrame) -> pd.DataFrame:
    """Размеры изображений и цветовые характеристики по классам."""
    rng = random.Random(config.SEED)
    sample = pd.concat(
        [g.sample(min(120, len(g)), random_state=config.SEED)
         for _, g in df.groupby("class")]
    )

    widths, heights, modes = [], [], []
    per_class = {c: {"r": [], "g": [], "b": [], "bright": [], "sat": []}
                 for c in config.CLASSES}

    for _, row in sample.iterrows():
        im = Image.open(row["filepath"]).convert("RGB")
        widths.append(im.width)
        heights.append(im.height)
        modes.append(im.mode)
        a = np.asarray(im, dtype=np.float32) / 255.0
        r, g, b = a[..., 0].mean(), a[..., 1].mean(), a[..., 2].mean()
        mx = a.max(axis=2)
        mn = a.min(axis=2)
        c = per_class[row["class"]]
        c["r"].append(r); c["g"].append(g); c["b"].append(b)
        c["bright"].append(a.mean())
        c["sat"].append(np.where(mx > 0, (mx - mn) / (mx + 1e-8), 0).mean())

    stats = pd.DataFrame({
        c: {k: float(np.mean(v)) for k, v in per_class[c].items()}
        for c in config.CLASSES
    }).T

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    axes[0].hist(widths, bins=20, color="#4c72b0")
    axes[0].set_title("Ширина, пикс.", fontsize=15, color="#000000", pad=10)
    axes[1].hist(heights, bins=20, color="#55a868")
    axes[1].set_title("Высота, пикс.", fontsize=15, color="#000000", pad=10)
    axes[2].bar(["R", "G", "B"],
                [stats["r"].mean(), stats["g"].mean(), stats["b"].mean()],
                color=["#c44e52", "#55a868", "#4c72b0"])
    axes[2].set_title("Каналы RGB", fontsize=15, color="#000000", pad=10)
    axes[2].set_ylim(0, 1)
    fig.suptitle("Размеры и цветовые характеристики", fontsize=16,
                 color="#000000", fontweight="bold")
    fig.tight_layout(pad=1.6, w_pad=2.4)
    fig.savefig(EDA_DIR / "image_sizes_channels.png", bbox_inches="tight")
    plt.close(fig)
    return stats


def plot_color_per_class(stats: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    x = np.arange(len(config.CLASSES))
    w = 0.26
    for j, (ch, col) in enumerate([("r", "#c44e52"), ("g", "#55a868"),
                                   ("b", "#4c72b0")]):
        axes[0].bar(x + (j - 1) * w, stats[ch], w, label=ch.upper(), color=col)
    axes[0].set_xticks(x, config.CLASSES)
    axes[0].set_title("Каналы RGB", fontsize=15, color="#000000", pad=10)
    axes[0].legend(framealpha=1.0, edgecolor="#000000")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("интенсивность")

    axes[1].bar(x - 0.2, stats["bright"], 0.4, label="яркость", color="#8172b2")
    axes[1].bar(x + 0.2, stats["sat"], 0.4, label="насыщенность",
                color="#ccb974")
    axes[1].set_xticks(x, config.CLASSES)
    axes[1].set_title("Яркость и насыщенность", fontsize=15, color="#000000",
                      pad=10)
    axes[1].legend(framealpha=1.0, edgecolor="#000000")
    axes[1].set_ylim(0, 1.05)
    fig.suptitle("Цветовые характеристики по классам", fontsize=16,
                 color="#000000", fontweight="bold")
    fig.tight_layout(pad=1.6, w_pad=2.8)
    fig.savefig(EDA_DIR / "color_per_class.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- примеры ---
def plot_samples(df: pd.DataFrame, per_class: int = 4) -> None:
    rng = random.Random(config.SEED)
    fig, axes = plt.subplots(per_class, len(config.CLASSES),
                             figsize=(len(config.CLASSES) * 2.2,
                                      per_class * 2.2))
    for j, cls in enumerate(config.CLASSES):
        paths = (df.loc[df["class"] == cls, "filepath"]
                 .sample(per_class, random_state=config.SEED).tolist())
        for i, p in enumerate(paths):
            ax = axes[i, j]
            ax.imshow(Image.open(p).convert("RGB"))
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(cls, fontsize=14, fontweight="bold", color="#000000")
    fig.suptitle("Примеры изображений по классам", fontsize=16,
                 color="#000000", fontweight="bold")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "samples.png")
    plt.close(fig)


def main() -> None:
    df = load_manifest()
    print(f"Изображений: {len(df)}")

    plot_class_distribution(df)
    stats = plot_sizes_and_channels(df)
    plot_color_per_class(stats)
    plot_samples(df)

    summary = {
        "total": int(len(df)),
        "counts": df["class"].value_counts().reindex(config.CLASSES).to_dict(),
        "mode": "RGB",
        "size_mode": "500x500",
        "color_stats": stats.round(4).to_dict(orient="index"),
    }
    with open(EDA_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(stats.round(3).to_string())
    print(f"Готово -> {EDA_DIR}")


if __name__ == "__main__":
    main()
