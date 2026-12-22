"""Обучение моделей: baseline | efficientnet | dinov2.

Запуск:
  python train.py --model baseline
  python train.py --model efficientnet
  python train.py --model dinov2
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from data import (DeFungiDataset, build_transforms, class_weights)  # noqa: E402
from models import (BaselineCNN, DinoAttentionHead, build_dino_backbone,
                    build_efficientnet, freeze_backbone, unfreeze_backbone)  # noqa: E402


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def make_loader(split: str, batch_size: int, shuffle: bool) -> DataLoader:
    ds = DeFungiDataset(split)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=config.NUM_WORKERS, pin_memory=False,
                      persistent_workers=config.NUM_WORKERS > 0)


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader,
             device: torch.device) -> tuple[float, float]:
    """Вернуть (mean loss, macro-F1)."""
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    total_loss, total_n, y_true, y_pred = 0.0, 0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += crit(logits, y).item()
        total_n += y.numel()
        y_true.extend(y.tolist())
        y_pred.extend(logits.argmax(1).tolist())
    return total_loss / total_n, f1_score(y_true, y_pred, average="macro")


class History:
    """Накопитель метрик эпох с сохранением в JSON.

    При сохранении подхватывает ранее записанные эпохи того же файла,
    чтобы многоэтапное обучение давало непрерывную кривую.
    """

    def __init__(self, path: Path):
        self.path = path
        self.rows: list[dict] = []
        if path.exists():
            with open(path, encoding="utf-8") as f:
                self.rows = json.load(f)

    def add(self, **kw) -> None:
        self.rows.append(kw)

    def save(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.rows, f, ensure_ascii=False, indent=2)


def train_loop(model: nn.Module, name: str, epochs: int, lr: float,
               batch_size: int, epoch_offset: int = 0,
               cosine_epochs: int | None = None) -> nn.Module:
    """Единый цикл обучения с косинусным расписанием и ранней остановкой."""
    device = config.get_device()
    print(f"[{name}] устройство: {device}")

    train_loader = make_loader("train", batch_size, True)
    val_loader = make_loader("val", batch_size, False)
    w = class_weights(DeFungiDataset("train")).to(device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=lr, weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(cosine_epochs or epochs, 1))

    history = History(config.REPORTS_DIR / f"history_{name}.json")
    best_f1, best_state, bad = -1.0, None, 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running, seen, correct = 0.0, 0, 0
        t0 = time.time()
        pbar = tqdm(train_loader, desc=f"[{name}] epoch {epoch}/{epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            running += loss.item() * y.numel()
            seen += y.numel()
            correct += (logits.argmax(1) == y).sum().item()
        sched.step()
        train_loss = running / seen
        train_acc = correct / seen

        val_loss, val_f1 = validate(model, val_loader, device)
        history.add(epoch=epoch + epoch_offset, train_loss=round(train_loss, 5),
                    train_acc=round(train_acc, 5),
                    val_loss=round(val_loss, 5),
                    val_macro_f1=round(val_f1, 5),
                    lr=opt.param_groups[0]["lr"],
                    epoch_time_s=round(time.time() - t0, 1))
        print(f"[{name}] ep {epoch}: train_loss={train_loss:.4f} "
              f"train_acc={train_acc:.4f} val_loss={val_loss:.4f} "
              f"val_macroF1={val_f1:.4f} ({time.time() - t0:.0f} c)")

        if val_f1 > best_f1:
            best_f1, bad = val_f1, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({
                "model_state": best_state,
                "model": name,
                "classes": config.CLASSES,
                "epoch": epoch + epoch_offset,
                "val_macro_f1": best_f1,
            }, config.MODELS_DIR / f"{name}.pt")
            print(f"[{name}] новый лучший val macro-F1: {best_f1:.4f} -> сохранён")
        else:
            bad += 1
            if bad >= config.PATIENCE:
                print(f"[{name}] ранняя остановка на эпохе {epoch}")
                break

    history.save()
    print(f"[{name}] обучение завершено за {time.time() - t_start:.0f} c; "
          f"лучший val macro-F1 = {best_f1:.4f}")
    return model


# ------------------------------------------------------------------ модели ---
def train_baseline() -> None:
    model = BaselineCNN().to(config.get_device())
    n = sum(p.numel() for p in model.parameters())
    print(f"BaselineCNN параметров: {n / 1e6:.2f} млн")
    train_loop(model, "baseline", config.EPOCHS_BASE, config.LR_BASE,
               config.BATCH_SIZE_BASE)


def train_efficientnet() -> None:
    device = config.get_device()
    model = build_efficientnet(pretrained=True).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"EfficientNet-B0 параметров: {n / 1e6:.2f} млн")

    # Этап 1: замороженный backbone, обучается только голова
    freeze_backbone(model)
    train_loop(model, "efficientnet", config.EPOCHS_TL_FROZEN,
               config.LR_TL_FROZEN, config.BATCH_SIZE_TL)

    # Этап 2: дообучение всей сети с меньшим LR (нумерация эпох продолжается)
    ck = torch.load(config.MODELS_DIR / "efficientnet.pt", weights_only=True)
    model.load_state_dict(ck["model_state"])
    unfreeze_backbone(model)
    train_loop(model, "efficientnet", config.EPOCHS_TL_FT,
               config.LR_TL_FT, config.BATCH_SIZE_TL,
               epoch_offset=config.EPOCHS_TL_FROZEN)


def train_dinov2() -> None:
    """Attention-голова обучается на предвычисленных признаках DINOv2."""
    device = config.get_device()
    data = np.load(config.FEATURES_PATH, allow_pickle=True)
    feats = data["features"].astype(np.float32)  # (N, 257, 384)
    labels = data["labels"]
    keys = data["keys"]

    df = pd.read_csv(config.SPLITS_CSV)
    split_of = dict(zip(df["filepath"], df["split"]))
    idx = {s: np.array([i for i, k in enumerate(keys) if split_of[k] == s])
           for s in ("train", "val")}

    n = sum(p.numel() for p in DinoAttentionHead().parameters())
    print(f"DINOv2 ViT-S/14 (заморожен) + attention-голова ({n / 1e6:.2f} млн параметров)")

    model = DinoAttentionHead().to(device)
    counts = np.bincount(labels[idx["train"]],
                         minlength=config.NUM_CLASSES).astype(np.float32)
    w = torch.tensor(counts.sum() / (config.NUM_CLASSES * counts),
                     device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=config.LR_DINO_HEAD,
                            weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=config.EPOCHS_DINO_HEAD)

    history = History(config.REPORTS_DIR / "history_dinov2.json")
    best_f1, best_state, bad = -1.0, None, 0
    tr_x = torch.from_numpy(feats[idx["train"]])
    tr_y = torch.from_numpy(labels[idx["train"]])
    va_x = torch.from_numpy(feats[idx["val"]])
    va_y = torch.from_numpy(labels[idx["val"]])

    t_start = time.time()
    bs = 128
    for epoch in range(1, config.EPOCHS_DINO_HEAD + 1):
        model.train()
        perm = torch.randperm(len(tr_x))
        running, seen, correct = 0.0, 0, 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            x = tr_x[b].to(device)
            y = tr_y[b].to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            running += loss.item() * y.numel()
            seen += y.numel()
            correct += (logits.argmax(1) == y).sum().item()
        sched.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(va_x), bs):
                preds.extend(
                    model(va_x[i:i + bs].to(device)).argmax(1).cpu().tolist())
        val_f1 = f1_score(va_y.tolist(), preds, average="macro")
        val_acc = np.mean(np.array(preds) == va_y.numpy())
        history.add(epoch=epoch, train_loss=round(running / seen, 5),
                    train_acc=round(correct / seen, 5),
                    val_loss=None, val_macro_f1=round(val_f1, 5),
                    val_acc=round(float(val_acc), 5),
                    lr=opt.param_groups[0]["lr"])
        print(f"[dinov2] ep {epoch}: train_loss={running / seen:.4f} "
              f"train_acc={correct / seen:.4f} val_macroF1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, bad = val_f1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= config.PATIENCE:
                print(f"[dinov2] ранняя остановка на эпохе {epoch}")
                break

    torch.save({"model_state": best_state, "model": "dinov2",
                "classes": config.CLASSES, "epoch": int(history.rows[-1]["epoch"]),
                "val_macro_f1": best_f1},
               config.MODELS_DIR / "dinov2.pt")
    history.save()
    print(f"[dinov2] готово за {time.time() - t_start:.0f} c; "
          f"лучший val macro-F1 = {best_f1:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["baseline", "efficientnet", "dinov2"])
    args = ap.parse_args()
    set_seed(config.SEED)
    {"baseline": train_baseline,
     "efficientnet": train_efficientnet,
     "dinov2": train_dinov2}[args.model]()


if __name__ == "__main__":
    main()
