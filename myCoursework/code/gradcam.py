"""Интерпретируемость: Grad-CAM (CNN-модели) и градиентно-взвешенная
attention-карта (DINOv2 + attention-голова).

Запуск: python gradcam.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from data import build_transforms  # noqa: E402
from evaluate import load_model  # noqa: E402
from models import (DinoAttentionHead, build_dino_backbone)  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 160, "font.size": 14,
    "axes.labelsize": 15, "axes.titlesize": 15,
    "xtick.labelsize": 13, "ytick.labelsize": 13,
    "axes.labelcolor": "#000000", "xtick.color": "#000000",
    "ytick.color": "#000000", "text.color": "#000000",
    "axes.titlecolor": "#000000", "axes.edgecolor": "#000000",
    "savefig.dpi": 220, "savefig.facecolor": "white",
})
DEVICE = config.get_device()


def _overlay(img_np: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """Наложить тепловую карту (0..1) на изображение (H,W,3), 0..255."""
    h, w = img_np.shape[:2]
    cam = F.interpolate(torch.from_numpy(cam)[None, None],
                        size=(h, w), mode="bilinear",
                        align_corners=False)[0, 0].numpy()
    cam = (cam - cam.min()) / (np.ptp(cam) + 1e-8)
    heat = plt.cm.jet(cam)[:, :, :3]  # H,W,3
    return (0.45 * img_np / 255.0 + 0.55 * heat).clip(0, 1)


class GradCamCNN:
    """Grad-CAM по выходу последнего свёрточного блока."""

    def __init__(self, model: torch.nn.Module):
        self.model = model.eval().to(DEVICE)
        self.act, self.grad = None, None
        # последний слой features: у baseline — features[-1], у EfficientNet — features[-1]
        target = self.model.features[-1]
        target.register_forward_hook(self._save_act)
        target.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, inp, out):
        self.act = out.detach()

    def _save_grad(self, module, gin, gout):
        self.grad = gout[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad()
        logits = self.model(x.to(DEVICE))
        logits[0, class_idx].backward()
        w = self.grad.mean(dim=(2, 3), keepdim=True)   # GAP по пространству
        cam = F.relu((w * self.act).sum(dim=1))[0]
        return cam.cpu().numpy()


class DinoRelevance:
    """Карта внимания attention-головы по патч-токенам ViT.

    Используются веса механизма внимания с обучаемым запросом (alpha_t):
    они показывают, какие патчи модель взвешивает при агрегации признаков.
    Дополнительно карта умножается на градиентно-взвешенную значимость
    токенов (аналог Grad-CAM по патч-токенам).
    """

    def __init__(self, head: DinoAttentionHead,
                 backbone: torch.nn.Module):
        self.head = head.eval().to(DEVICE)
        self.backbone = backbone.eval().to(DEVICE)

    def __call__(self, x: torch.Tensor, class_idx: int,
                 tokens: torch.Tensor | None = None) -> np.ndarray:
        """tokens: (1, 257, 384) — если None, вычисляются из x."""
        if tokens is None:
            with torch.no_grad():
                tokens = self.backbone.forward_features(x.to(DEVICE))
        tokens = tokens.to(DEVICE)
        # 1) веса attention-головы (16×16)
        self.head.zero_grad()
        with torch.no_grad():
            _ = self.head(tokens)
        attn = self.head.last_attention[0, 0].cpu().numpy()  # (256,)
        s = int(np.sqrt(attn.size))                          # 16
        attn_map = attn.reshape(s, s)

        # 2) градиентно-взвешенная значимость токенов
        tokens = tokens.clone().requires_grad_(True)
        logits = self.head(tokens)
        logits[0, class_idx].backward()
        grad = tokens.grad[0, 1:]
        feat = tokens[0, 1:].detach()
        rel = F.relu((grad * feat).mean(-1)).detach().cpu().numpy()
        rel_map = rel.reshape(s, s)

        rel_norm = rel_map / (np.ptp(rel_map) + 1e-8)
        combined = attn_map * (0.5 + rel_norm)
        return combined


def pick_examples() -> pd.DataFrame:
    """По одному верно классифицированному изображению каждого класса
    (с максимальной уверенностью модели среди содержательных кадров)."""
    from evaluate import collect_predictions
    logits, y_true = collect_predictions("efficientnet")
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    y_pred = logits.argmax(1)
    df = pd.read_csv(config.SPLITS_CSV)
    test = df.loc[df["split"] == "test"].reset_index(drop=True)
    rows = []
    for i, cls in enumerate(config.CLASSES):
        ok = np.where((y_true == i) & (y_pred == i))[0]
        # содержательность кадра: std интенсивности (исключаем пустые поля)
        stds = []
        for idx in ok:
            a = np.asarray(Image.open(test.iloc[int(idx)]["filepath"])
                           .convert("L").resize((64, 64)), dtype=np.float32)
            stds.append(a.std())
        contentful = ok[np.asarray(stds) > 0.10]
        if len(contentful) == 0:
            contentful = ok
        best = contentful[np.argmax(probs[contentful, i])]
        rows.append(test.iloc[int(best)])
    return pd.DataFrame(rows)


def main() -> None:
    tf = build_transforms(train=False)
    examples = pick_examples()
    print(examples[["filepath", "class"]].to_string())

    baseline = load_model("baseline")
    effnet = load_model("efficientnet")
    gc_base = GradCamCNN(baseline)
    gc_eff = GradCamCNN(effnet)
    backbone = build_dino_backbone(DEVICE)
    head = load_model("dinov2")
    rel_dino = DinoRelevance(head, backbone)

    cls_to_idx = {c: i for i, c in enumerate(config.CLASSES)}
    n_models = 4
    fig, axes = plt.subplots(len(examples), n_models,
                             figsize=(n_models * 2.5, len(examples) * 2.5))
    col_titles = ["оригинал", "baseline CNN\nGrad-CAM",
                  "EfficientNet-B0\nGrad-CAM", "DINOv2\nattention-карта"]

    for r, (_, row) in enumerate(examples.iterrows()):
        img = Image.open(row["filepath"]).convert("RGB")
        img_small = img.resize((config.IMG_SIZE, config.IMG_SIZE))
        x = tf(img).unsqueeze(0)
        cls = cls_to_idx[row["class"]]

        axes[r, 0].imshow(img_small)
        axes[r, 0].set_ylabel(f"класс {row['class']}", fontsize=14,
                              color="#000000", fontweight="bold")
        axes[r, 1].imshow(_overlay(np.asarray(img_small), gc_base(x, cls)))
        axes[r, 2].imshow(_overlay(np.asarray(img_small), gc_eff(x, cls)))
        map_d = rel_dino(x, cls)
        axes[r, 3].imshow(_overlay(np.asarray(img_small), map_d))
        for c in range(n_models):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=13,
                                      color="#000000", fontweight="bold")

    fig.suptitle("Интерпретируемость: тепловые карты внимания моделей",
                 fontsize=16, color="#000000", fontweight="bold")
    fig.tight_layout()
    out = config.REPORTS_DIR / "gradcam_overview.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранено -> {out}")


if __name__ == "__main__":
    main()
