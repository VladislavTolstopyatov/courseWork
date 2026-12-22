"""Устойчивость моделей к искажениям входных данных.

Семейства искажений: гауссов шум, яркость, контраст, JPEG-сжатие.
Каждое условие применяется к тестовой выборке, считается Accuracy и
macro-F1 для всех трёх моделей.

Запуск: python robustness.py
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from data import DeFungiDataset  # noqa: E402
from models import (DinoAttentionHead, build_dino_backbone)  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 160, "font.size": 13,
    "axes.labelsize": 14, "axes.titlesize": 15,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "axes.labelcolor": "#000000", "xtick.color": "#000000",
    "ytick.color": "#000000", "text.color": "#000000",
    "axes.titlecolor": "#000000", "axes.edgecolor": "#000000",
    "savefig.dpi": 200, "savefig.facecolor": "white",
})
DEVICE = config.get_device()


# ------------------------------------------------------------ искажения ---
def add_noise(img: Image.Image, sigma: float) -> Image.Image:
    a = np.asarray(img).astype(np.float32)
    noise = np.random.default_rng(0).normal(0, sigma, a.shape)
    return Image.fromarray(np.clip(a + noise, 0, 255).astype(np.uint8))


def change_brightness(img: Image.Image, delta: float) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(1.0 + delta / 255.0)


def change_contrast(img: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(factor)


def jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# условия: (семейство, уровень, функция)
def conditions():
    yield "clean", 0, (lambda im: im)
    for s in (5, 15, 30):
        yield "gauss_noise", s, (lambda im, s=s: add_noise(im, s))
    for d in (20, 40):
        yield "brightness", d, (lambda im, d=d: change_brightness(im, d))
    for k in (0.7, 0.5):
        yield "contrast", k, (lambda im, k=k: change_contrast(im, k))
    for q in (70, 30):
        yield "jpeg", q, (lambda im, q=q: jpeg_compress(im, q))


# ---------------------------------------------------------------- модели ---
def load_cnn(name: str):
    from evaluate import load_model
    return load_model(name)


def main() -> None:
    from torchvision import transforms

    eval_tf = transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])

    ds = DeFungiDataset("test")
    y_true = ds.labels().numpy()
    paths = ds.df["filepath"].tolist()

    baseline, effnet = load_cnn("baseline"), load_cnn("efficientnet")
    backbone = build_dino_backbone(DEVICE)
    dino_head: DinoAttentionHead = load_cnn("dinov2")  # type: ignore[assignment]

    rows = []
    for fam, sev, fn in conditions():
        t0 = time.time()
        xs = torch.stack([
            eval_tf(fn(Image.open(p).convert("RGB")))
            for p in paths
        ])
        print(f"[{fam}={sev}] данные готовы ({time.time() - t0:.0f} c)")

        preds = {}
        for name, model in [("baseline", baseline),
                            ("efficientnet", effnet)]:
            out = []
            with torch.no_grad():
                for i in range(0, len(xs), 32):
                    out.append(model(xs[i:i + 32].to(DEVICE)).argmax(1).cpu())
            preds[name] = torch.cat(out).numpy()

        out = []
        with torch.no_grad():
            for i in range(0, len(xs), 16):
                tok = backbone.forward_features(xs[i:i + 16].to(DEVICE))
                out.append(dino_head(tok).argmax(1).cpu())
        preds["dinov2"] = torch.cat(out).numpy()

        for name, yp in preds.items():
            rows.append({
                "distortion": fam, "severity": sev, "model": name,
                "accuracy": accuracy_score(y_true, yp),
                "f1_macro": f1_score(y_true, yp, average="macro",
                                     zero_division=0),
            })
            print(f"  {name}: acc={rows[-1]['accuracy']:.3f} "
                  f"f1={rows[-1]['f1_macro']:.3f}")
        del xs

    df = pd.DataFrame(rows)
    df.to_csv(config.REPORTS_DIR / "robustness.csv", index=False,
              encoding="utf-8-sig")

    # --- график: Accuracy по уровням искажений ---
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    panels = [("gauss_noise", [5, 15, 30], "Гауссов шум σ"),
              ("brightness", [20, 40], "Яркость +Δ"),
              ("contrast", [0.5, 0.7], "Контраст ×k"),
              ("jpeg", [30, 70], "JPEG quality")]
    for ax, (fam, sevs, title) in zip(axes, panels):
        clean = df[(df["distortion"] == "clean")]
        sev_sorted = sorted(sevs)
        for name in ["baseline", "efficientnet", "dinov2"]:
            vals = [float(clean[clean["model"] == name]["accuracy"].iloc[0])]
            vals += [float(df[(df["distortion"] == fam) &
                              (df["severity"] == s) &
                              (df["model"] == name)]["accuracy"].iloc[0])
                     for s in sev_sorted]
            xs = [0] + sev_sorted
            ax.plot(xs, vals, "o-", label=name)
        ax.set_title(title)
        ax.set_xlabel("уровень искажения")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=8)
    fig.suptitle("Устойчивость к искажениям входных данных (тестовая выборка)")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "robustness_curves.png")
    plt.close(fig)
    print(f"Артефакты -> {config.REPORTS_DIR}")


if __name__ == "__main__":
    main()
