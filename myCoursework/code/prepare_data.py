"""Стратифицированное разбиение датасета на train/val/test (70/15/15).

Результат: code/data/splits.csv со столбцами filepath, class, split.
Запуск: python prepare_data.py
"""
from __future__ import annotations

import random
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import config  # noqa: E402


def build_manifest() -> pd.DataFrame:
    """Собрать список всех изображений по папкам классов."""
    rows = []
    for cls in config.CLASSES:
        for f in sorted((config.DATA_DIR / cls).glob("*.jpg")):
            rows.append({"filepath": str(f), "class": cls})
    return pd.DataFrame(rows)


def stratified_split(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Внутри каждого класса перемешать и поделить 70/15/15."""
    rng = random.Random(seed)
    out = []
    for cls in config.CLASSES:
        paths = df.loc[df["class"] == cls, "filepath"].tolist()
        rng.shuffle(paths)
        n = len(paths)
        n_val = round(n * config.VAL_FRACTION)
        n_test = round(n * config.TEST_FRACTION)
        splits = (
            ["train"] * (n - n_val - n_test)
            + ["val"] * n_val
            + ["test"] * n_test
        )
        out.extend({"filepath": p, "class": cls, "split": s}
                   for p, s in zip(paths, splits))
    return pd.DataFrame(out)


def main() -> None:
    df = build_manifest()
    df = stratified_split(df, config.SEED)
    df.to_csv(config.SPLITS_CSV, index=False)

    print(f"Всего изображений: {len(df)} -> {config.SPLITS_CSV}")
    tab = df.pivot_table(index="class", columns="split", values="filepath",
                         aggfunc="count", fill_value=0)
    tab = tab.reindex(columns=["train", "val", "test"])
    tab["total"] = tab.sum(axis=1)
    tab["%"] = (tab["total"] / len(df) * 100).round(1)
    print(tab.to_string())


if __name__ == "__main__":
    main()
