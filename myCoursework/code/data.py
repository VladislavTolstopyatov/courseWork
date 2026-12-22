"""Dataset, transforms и аугментации."""
from __future__ import annotations

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

import config


def build_transforms(train: bool) -> transforms.Compose:
    """Аугментации для train; детерминированное приведение для val/test."""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(config.IMG_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD),
    ])


class DeFungiDataset(Dataset):
    """Изображения из splits.csv (один split) -> (tensor, class_index)."""

    def __init__(self, split: str, transform: transforms.Compose | None = None):
        df = pd.read_csv(config.SPLITS_CSV)
        self.df = df.loc[df["split"] == split].reset_index(drop=True)
        self.transform = transform or build_transforms(train=(split == "train"))
        self.class_to_idx = {c: i for i, c in enumerate(config.CLASSES)}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        return self.transform(img), self.class_to_idx[row["class"]]

    def labels(self) -> torch.Tensor:
        """Метки всех примеров (для расчёта весов классов)."""
        return torch.tensor([self.class_to_idx[c] for c in self.df["class"]])


def class_weights(ds: DeFungiDataset) -> torch.Tensor:
    """Обратные частоты классов, нормированные на среднее 1."""
    counts = torch.bincount(ds.labels(), minlength=config.NUM_CLASSES).float()
    w = counts.sum() / (config.NUM_CLASSES * counts)
    return w
