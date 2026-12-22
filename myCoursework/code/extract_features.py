"""Предвычисление признаков DINOv2 ViT-S/14 для всех изображений.

Замороженный backbone прогоняется один раз; токены (CLS + 256 патчей,
dim=384) сохраняются в data/dinov2_features.npz в float16.
Запуск: python extract_features.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from data import build_transforms  # noqa: E402
from models import build_dino_backbone  # noqa: E402


def main() -> None:
    device = config.get_device()
    print(f"Устройство: {device}; загрузка DINOv2 ({config.DINO_TIMM_NAME})...")
    backbone = build_dino_backbone(device)
    tf = build_transforms(train=False)

    df = pd.read_csv(config.SPLITS_CSV)
    feats, labels, keys = [], [], []

    t0 = time.time()
    for _, row in tqdm(list(df.iterrows()), desc="DINOv2 features"):
        img = tf(Image.open(row["filepath"]).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            tok = backbone.forward_features(img.to(device))  # (1, 257, 384)
        feats.append(tok.squeeze(0).to(torch.float16).cpu().numpy())
        labels.append(int(config.CLASSES.index(row["class"])))
        keys.append(row["filepath"])
    print(f"Время извлечения: {time.time() - t0:.0f} c")

    arr = np.stack(feats).astype(np.float16)
    np.savez_compressed(config.FEATURES_PATH,
                        features=arr,
                        labels=np.array(labels),
                        keys=np.array(keys, dtype=object))
    mb = config.FEATURES_PATH.stat().st_size / 1e6
    print(f"Сохранено {arr.shape} в {config.FEATURES_PATH} ({mb:.0f} МБ)")


if __name__ == "__main__":
    main()
