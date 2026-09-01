"""Загрузка creditcard.csv, цель — Amount (регрессия)."""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split

CREDITCARD_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/"
    "data/creditcard.csv"
)

# Class — метка мошенничества, не признак для Amount (утечка).
LEAKAGE_COLUMNS = ("Amount", "Class")


class SplitResult(NamedTuple):
    """60% train, 20% val, 20% test. x_cv = train+val для CV."""

    x_train: pd.DataFrame
    x_val: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    x_cv: pd.DataFrame
    y_cv: pd.Series
    feature_names: tuple[str, ...]


class AmountDataset:
    """Credit Card Fraud Detection: Time + V1..V28 → Amount."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "creditcard.csv"

    def load(self) -> pd.DataFrame:
        """Читаю csv. Нет файла — качаю."""
        if self._needs_download():
            self._download()
        frame = pd.read_csv(self.path)
        amount = frame["Amount"]
        print(
            f"[AmountDataset] rows={len(frame)}, "
            f"Amount mean={amount.mean():.2f}, "
            f"std={amount.std():.2f}, "
            f"max={amount.max():.2f}, "
            f"p99={amount.quantile(0.99):.2f}"
        )
        return frame

    def prepare(
        self,
        frame: pd.DataFrame,
        *,
        test_size: float = 0.2,
        val_size: float = 0.2,
        random_state: int = 42,
    ) -> SplitResult:
        """
        Сплит 60/20/20. Class не беру в X — это утечка.
        Масштабирование только внутри Pipeline на каждом фолде/fit.
        """
        features = frame.drop(columns=list(LEAKAGE_COLUMNS))
        target = frame["Amount"].astype(float)
        names = tuple(str(col) for col in features.columns)

        x_cv, x_test, y_cv, y_test = train_test_split(
            features,
            target,
            test_size=test_size,
            random_state=random_state,
        )
        relative_val = val_size / (1.0 - test_size)
        x_train, x_val, y_train, y_val = train_test_split(
            x_cv,
            y_cv,
            test_size=relative_val,
            random_state=random_state,
        )

        x_cv = pd.concat([x_train, x_val]).sort_index()
        y_cv = pd.concat([y_train, y_val]).sort_index()

        print(
            f"[AmountDataset] признаки ({len(names)}): "
            f"Time, V1..V28 (без Class)"
        )
        print(
            f"[AmountDataset] split 60/20/20: "
            f"train={len(y_train)}, val={len(y_val)}, test={len(y_test)}"
        )
        print(
            "[AmountDataset] цель: log1p(Amount) в модели, "
            "метрики на исходном Amount"
        )
        print("[AmountDataset] test не участвует в CV и подборе параметров")
        return SplitResult(
            x_train=x_train,
            x_val=x_val,
            x_test=x_test,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
            x_cv=x_cv,
            y_cv=y_cv,
            feature_names=names,
        )

    def _needs_download(self) -> bool:
        if not self.path.exists():
            return True
        with self.path.open("r", encoding="utf-8", errors="ignore") as handle:
            first = handle.readline()
        return first.startswith("version https://git-lfs")

    def _download(self) -> None:
        print(f"[AmountDataset] Скачиваю {CREDITCARD_URL}")
        try:
            urllib.request.urlretrieve(CREDITCARD_URL, self.path)
        except OSError as exc:
            if self.path.exists():
                self.path.unlink()
            raise RuntimeError(
                "Не удалось скачать датасет. Положите creditcard.csv "
                f"в {self.data_dir} вручную (Kaggle: mlg-ulb/"
                "creditcardfraud)."
            ) from exc
        print(f"[AmountDataset] Сохранено: {self.path}")
