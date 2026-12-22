"""Оценка всех моделей на тестовой выборке: метрики, ROC, матрицы ошибок.

Запуск: python evaluate.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from data import DeFungiDataset, build_transforms  # noqa: E402
from models import (BaselineCNN, DinoAttentionHead,  # noqa: E402
                    build_dino_backbone, build_efficientnet)

plt.rcParams.update({
    "figure.dpi": 160, "font.size": 15,
    "axes.labelsize": 16, "axes.titlesize": 17,
    "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "axes.labelcolor": "#000000", "xtick.color": "#000000",
    "ytick.color": "#000000", "text.color": "#000000",
    "axes.titlecolor": "#000000", "axes.edgecolor": "#000000",
    "savefig.dpi": 220, "savefig.facecolor": "white",
})
DEVICE = config.get_device()


def load_model(name: str) -> nn.Module:
    """Восстановить модель из чекпоинта models/<name>.pt."""
    ck = torch.load(config.MODELS_DIR / f"{name}.pt", weights_only=True)
    if name == "baseline":
        model = BaselineCNN()
    elif name == "efficientnet":
        model = build_efficientnet(pretrained=False)
    elif name == "dinov2":
        model = DinoAttentionHead()
    else:
        raise ValueError(name)
    model.load_state_dict(ck["model_state"])
    model.eval()
    return model.to(DEVICE)


@torch.no_grad()
def collect_predictions(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Логиты и метки на тесте. Для DINOv2 используются предвычисленные
    признаки (data/dinov2_features.npz); если кэша нет — признаки
    вычисляются на лету замороженным backbone."""
    test_ds = DeFungiDataset("test")
    y_true = test_ds.labels().numpy()

    if name == "dinov2":
        model = load_model(name)
        if config.FEATURES_PATH.exists():
            data = np.load(config.FEATURES_PATH, allow_pickle=True)
            feats = data["features"].astype(np.float32)
            keys = data["keys"]
            df = pd.read_csv(config.SPLITS_CSV)
            pos_of = {k: i for i, k in enumerate(keys)}
            order = [pos_of[p] for p in test_ds.df["filepath"]]
            tokens_all = torch.from_numpy(feats[order]).to(DEVICE)
        else:
            test_cache = config.REPORTS_DIR / "dinov2_test_tokens.npz"
            if test_cache.exists():
                print(f"Загрузка кэша теста: {test_cache.name}")
                tokens_all = torch.from_numpy(
                    np.load(test_cache)["tokens"].astype(np.float32)
                ).to(DEVICE)
            else:
                print("Кэш признаков не найден — вычисляются на лету (тест)...")
                backbone = build_dino_backbone(DEVICE)
                tf = build_transforms(train=False)
                from PIL import Image
                tokens_all = []
                for p in tqdm(test_ds.df["filepath"], desc="DINOv2 features"):
                    img = tf(Image.open(p).convert("RGB")).unsqueeze(0)
                    tokens_all.append(
                        backbone.forward_features(img.to(DEVICE)).squeeze(0).cpu())
                tokens_cpu = torch.stack(tokens_all)
                np.savez_compressed(
                    test_cache,
                    tokens=tokens_cpu.numpy().astype(np.float16))
                print(f"Кэш теста сохранён: {test_cache}")
                tokens_all = tokens_cpu.to(DEVICE)
        logits = []
        for i in range(0, len(tokens_all), 256):
            logits.append(model(tokens_all[i:i + 256]).cpu())
        return torch.cat(logits).numpy(), y_true

    loader = DataLoader(test_ds, batch_size=32, shuffle=False,
                        num_workers=config.NUM_WORKERS)
    model = load_model(name)
    logits = []
    for x, _ in tqdm(loader, desc=f"test {name}"):
        logits.append(model(x.to(DEVICE)).cpu())
    return torch.cat(logits).numpy(), y_true


def param_count(name: str) -> tuple[int, int]:
    """(общее число параметров, число обучаемых)."""
    if name == "baseline":
        m = BaselineCNN()
        return sum(p.numel() for p in m.parameters()), \
            sum(p.numel() for p in m.parameters())
    if name == "efficientnet":
        m = build_efficientnet(pretrained=False)
        return sum(p.numel() for p in m.parameters()), \
            sum(p.numel() for p in m.parameters())
    backbone = build_dino_backbone(DEVICE)
    head = DinoAttentionHead()
    return (sum(p.numel() for p in backbone.parameters())
            + sum(p.numel() for p in head.parameters()),
            sum(p.numel() for p in head.parameters()))


@torch.no_grad()
def latency_ms(name: str, n_runs: int = 60) -> float:
    """Средняя латентность инференса одного изображения, мс."""
    x = torch.randn(1, 3, config.IMG_SIZE, config.IMG_SIZE).to(DEVICE)
    if name == "dinov2":
        backbone = build_dino_backbone(DEVICE)
        head = load_model("dinov2")

        def run():
            head(backbone.forward_features(x))
    else:
        model = load_model(name)
        run = lambda: model(x)  # noqa: E731
    run()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        run()
    return (time.perf_counter() - t0) / n_runs * 1000


def main() -> None:
    test_ds = DeFungiDataset("test")
    print(f"Тестовая выборка: {len(test_ds)} изображений")

    results, per_class_rows = {}, []
    roc_data, cm_data = {}, {}

    for name in ["baseline", "efficientnet", "dinov2"]:
        logits, y_true = collect_predictions(name)
        y_prob = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        y_pred = logits.argmax(1)

        res = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision_score(y_true, y_pred, average="macro",
                                               zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, average="macro",
                                         zero_division=0),
            "f1_macro": f1_score(y_true, y_pred, average="macro",
                                 zero_division=0),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
            "roc_auc_macro": roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro"),
        }
        n_params, n_trainable = param_count(name)
        res["params_mln"] = n_params / 1e6
        res["trainable_mln"] = n_trainable / 1e6
        ck = torch.load(config.MODELS_DIR / f"{name}.pt", weights_only=True)
        res["checkpoint_mb"] = (config.MODELS_DIR / f"{name}.pt").stat().st_size / 1e6
        res["latency_ms"] = latency_ms(name)
        res["best_epoch"] = ck["epoch"]
        results[name] = res

        for i, cls in enumerate(config.CLASSES):
            per_class_rows.append({
                "model": name, "class": cls,
                "precision": precision_score(y_true, y_pred, labels=[i],
                                             average="macro", zero_division=0),
                "recall": recall_score(y_true, y_pred, labels=[i],
                                       average="macro", zero_division=0),
                "f1": f1_score(y_true, y_pred, labels=[i], average="macro",
                               zero_division=0),
                "support": int((y_true == i).sum()),
            })

        cm_data[name] = confusion_matrix(y_true, y_pred)
        fpr_tpr = {}
        for i, cls in enumerate(config.CLASSES):
            fpr, tpr, _ = roc_curve((y_true == i).astype(int), y_prob[:, i])
            fpr_tpr[cls] = (fpr, tpr)
        roc_data[name] = fpr_tpr
        print(f"{name}: acc={res['accuracy']:.3f} f1_macro={res['f1_macro']:.3f} "
              f"auc={res['roc_auc_macro']:.3f}")

    # --- таблица сравнения ---
    df = pd.DataFrame(results).T
    df.to_csv(config.REPORTS_DIR / "comparison.csv", encoding="utf-8-sig")
    with open(config.REPORTS_DIR / "comparison.json", "w",
              encoding="utf-8") as f:
        json.dump({k: {m: float(v) for m, v in r.items()}
                   for k, r in results.items()}, f,
                  ensure_ascii=False, indent=2)
    print(df.to_string())

    # --- per-class метрики ---
    pc = pd.DataFrame(per_class_rows)
    pc.to_csv(config.REPORTS_DIR / "per_class.csv", index=False,
              encoding="utf-8-sig")

    # --- ROC-кривые (по классам для каждой модели) ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, name in zip(axes, ["baseline", "efficientnet", "dinov2"]):
        for cls, (fpr, tpr) in roc_data[name].items():
            ax.plot(fpr, tpr, lw=1.5, label=f"{cls}")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(name, color="#000000", fontweight="bold")
        ax.set_xlabel("False Positive Rate", color="#000000")
        ax.set_ylabel("True Positive Rate", color="#000000")
        ax.tick_params(colors="#000000")
        ax.legend(fontsize=12, labelcolor="#000000")
    fig.suptitle("ROC-кривые по классам (one-vs-rest)",
                 fontsize=17, color="#000000", fontweight="bold")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "roc_curves.png")
    plt.close(fig)

    # --- матрицы ошибок ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0))
    for ax, name in zip(axes, ["baseline", "efficientnet", "dinov2"]):
        cm = cm_data[name]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(5), config.CLASSES)
        ax.set_yticks(range(5), config.CLASSES)
        ax.set_title(name, color="#000000", fontweight="bold")
        ax.set_xlabel("предсказано", color="#000000")
        ax.set_ylabel("истина", color="#000000")
        ax.tick_params(colors="#000000")
        for r in range(5):
            for c in range(5):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                        fontsize=13, fontweight="bold",
                        color="white" if cm[r, c] > cm.max() / 2 else "#000000")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.suptitle("Матрицы ошибок на тестовой выборке",
                 fontsize=17, color="#000000", fontweight="bold")
    fig.savefig(config.REPORTS_DIR / "confusion_matrices.png",
                bbox_inches="tight")
    plt.close(fig)

    # --- кривые обучения ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, name in zip(axes, ["baseline", "efficientnet", "dinov2"]):
        hist = json.load(open(config.REPORTS_DIR / f"history_{name}.json",
                              encoding="utf-8"))
        ep = [h["epoch"] for h in hist]
        ax.plot(ep, [h["train_loss"] for h in hist], "o-", ms=3,
                label="train loss")
        ax2 = ax.twinx()
        ax2.plot(ep, [h["train_acc"] for h in hist], "s-", ms=3,
                 color="tab:red", label="train acc")
        if "val_macro_f1" in hist[0] and hist[0]["val_macro_f1"] is not None:
            ax2.plot(ep, [h["val_macro_f1"] for h in hist], "^-", ms=3,
                     color="tab:green", label="val macro-F1")
        ax.set_title(name)
        ax.set_xlabel("эпоха")
        ax.set_ylabel("loss")
        ax2.set_ylabel("acc / F1")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8)
    fig.suptitle("Кривые обучения")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "training_curves.png")
    plt.close(fig)
    print(f"Артефакты -> {config.REPORTS_DIR}")


if __name__ == "__main__":
    main()
