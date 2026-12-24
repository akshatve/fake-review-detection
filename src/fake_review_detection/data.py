"""Dataset loading and the 70/15/15 stratified split."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
LABELS = {"OR": 0, "CG": 1}  # OR = original (human), CG = computer-generated


@dataclass
class Split:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray

    @property
    def X_trainval(self):
        return np.concatenate([self.X_train, self.X_val])

    @property
    def y_trainval(self):
        return np.concatenate([self.y_train, self.y_val])


def load_reviews(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See data/README.md for download instructions."
        )
    return pd.read_csv(path)


def split_reviews(df):
    """Split into 70% train, 15% validation, 15% test, stratified by label."""
    X = df["text_"].to_numpy(dtype=object)
    y = df["label"].map(LABELS).to_numpy()
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=SEED, stratify=y_rest
    )
    return Split(X_train, X_val, X_test, y_train, y_val, y_test)
