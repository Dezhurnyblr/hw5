"""Метрики регрессии, CV-сводка, paired t-test."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    mean_squared_log_error,
    r2_score,
)

# Чем меньше число — тем проще модель (при незначимом t-test берём проще).
COMPLEXITY = {
    "RandomForest": 2,
    "ExtraTrees": 2,
    "GradientBoosting": 3,
    "LightGBM": 4,
    "XGBoost": 4,
}


def diagnose_overfitting(
    train_r2: float,
    val_r2: float,
    *,
    light: float = 0.03,
    strong: float = 0.08,
) -> str:
    """Диагноз по разрыву R²(train) − R²(val)."""
    gap = float(train_r2) - float(val_r2)
    if gap < light:
        return "Нет заметного переобучения"
    if gap < strong:
        return "Лёгкое переобучение"
    return "Переобучение"


class ModelEvaluator:
    """Главная метрика выбора — R². Ещё RMSE, MAE, MSE, MAPE, MSLE."""

    def metrics(self, y_true: Any, y_pred: Any) -> dict[str, float]:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        mse = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))

        # MAPE на нулевых Amount взрывается — считаю только где Amount >= 1.
        mask = y_true >= 1.0
        if mask.sum() > 0:
            mape = float(
                mean_absolute_percentage_error(y_true[mask], y_pred[mask])
            )
        else:
            mape = float("nan")
        y_true_pos = np.clip(y_true, 0.0, None)
        y_pred_pos = np.clip(y_pred, 0.0, None)
        msle = float(mean_squared_log_error(y_true_pos + 1e-6, y_pred_pos + 1e-6))
        return {
            "r2": r2,
            "rmse": rmse,
            "mae": mae,
            "mse": mse,
            "mape": mape,
            "msle": msle,
        }

    def print_report(
        self,
        y_true: Any,
        y_pred: Any,
        *,
        title: str,
    ) -> dict[str, float]:
        result = self.metrics(y_true, y_pred)
        print(f"\n[{title}]")
        print(f"R²:    {result['r2']:.4f}")
        print(f"RMSE:  {result['rmse']:.4f}")
        print(f"MAE:   {result['mae']:.4f}")
        print(f"MSE:   {result['mse']:.4f}")
        print(f"MAPE:  {result['mape']:.4f}")
        print(f"MSLE:  {result['msle']:.4f}")
        return result

    def cv_table(
        self,
        fold_r2: dict[str, np.ndarray],
        fold_rmse: dict[str, np.ndarray],
        fold_r2_train: dict[str, np.ndarray] | None = None,
    ) -> pd.DataFrame:
        rows = []
        for name, r2_scores in fold_r2.items():
            rmse_scores = fold_rmse[name]
            row: dict[str, Any] = {
                "model": name,
                "r2_mean": round(float(r2_scores.mean()), 4),
                "r2_std": round(float(r2_scores.std()), 4),
                "rmse_mean": round(float(rmse_scores.mean()), 4),
                "rmse_std": round(float(rmse_scores.std()), 4),
            }
            if fold_r2_train is not None and name in fold_r2_train:
                train_mean = float(fold_r2_train[name].mean())
                val_mean = float(r2_scores.mean())
                row["r2_train_mean"] = round(train_mean, 4)
                row["gap"] = round(train_mean - val_mean, 4)
            rows.append(row)
        table = pd.DataFrame(rows).sort_values("r2_mean", ascending=False)
        print("\nCV KFold(5), метрика выбора = R²:")
        print(table.to_string(index=False))
        return table

    def print_overfit_check(
        self,
        model_name: str,
        train_r2: float,
        val_r2: float,
        *,
        light: float = 0.03,
        strong: float = 0.08,
    ) -> str:
        """Печать как в финальном отчёте: train / val / разрыв / диагноз."""
        gap = float(train_r2) - float(val_r2)
        verdict = diagnose_overfitting(
            train_r2, val_r2, light=light, strong=strong
        )
        print(f"\nПРОВЕРКА НА ПЕРЕОБУЧЕНИЕ ({model_name})")
        print(f"R² train: {train_r2:.3f}")
        print(f"R² val:   {val_r2:.3f}")
        print(f"разрыв:   {gap:.3f}")
        print(f"→ {verdict}")
        return verdict

    def cv_overfit_report(
        self,
        fold_r2_train: dict[str, np.ndarray],
        fold_r2_val: dict[str, np.ndarray],
    ) -> pd.DataFrame:
        """Сводка переобучения по KFold: mean train / val R² и gap."""
        rows = []
        print("\nKFold: метрика переобучения (R² train vs val по фолдам)")
        for name in fold_r2_val:
            train_mean = float(fold_r2_train[name].mean())
            val_mean = float(fold_r2_val[name].mean())
            gap = train_mean - val_mean
            verdict = diagnose_overfitting(train_mean, val_mean)
            rows.append(
                {
                    "model": name,
                    "r2_train": round(train_mean, 4),
                    "r2_val": round(val_mean, 4),
                    "gap": round(gap, 4),
                    "verdict": verdict,
                }
            )
            self.print_overfit_check(name, train_mean, val_mean)
        table = pd.DataFrame(rows).sort_values("r2_val", ascending=False)
        print("\nСводка KFold overfit:")
        print(table.to_string(index=False))
        return table

    def pick_best(
        self,
        fold_r2: dict[str, np.ndarray],
        *,
        alpha: float = 0.05,
    ) -> str:
        """Лучшая по R². Если t-test незначим — более простую."""
        means = {
            name: float(scores.mean()) for name, scores in fold_r2.items()
        }
        ranked = sorted(means, key=means.get, reverse=True)
        top = ranked[0]
        if len(ranked) == 1:
            return top
        second = ranked[1]
        stat, p_value = ttest_rel(fold_r2[top], fold_r2[second])
        print(
            f"\n[Evaluator] paired t-test по фолдам: {top} vs {second}"
        )
        print(f"t={stat:.3f}, p={p_value:.4f}")
        significant = (not np.isnan(p_value)) and (p_value < alpha)
        if significant:
            print(f"[Evaluator] Разница значимая (p<{alpha}), беру {top}")
            return top

        chosen = min((top, second), key=lambda name: COMPLEXITY[name])
        print(
            f"[Evaluator] Разница незначимая (p>={alpha}), "
            f"беру более простую: {chosen}"
        )
        return chosen

    def overfit_table(
        self,
        *,
        y_train: Any,
        p_train: Any,
        y_val: Any,
        p_val: Any,
        y_test: Any | None = None,
        p_test: Any | None = None,
        model_name: str = "model",
        gap_limit: float = 0.08,
    ) -> pd.DataFrame:
        parts: list[tuple[str, Any, Any]] = [
            ("train", y_train, p_train),
            ("val", y_val, p_val),
        ]
        if y_test is not None and p_test is not None:
            parts.append(("test", y_test, p_test))

        rows = []
        metrics_by_split: dict[str, dict[str, float]] = {}
        for split_name, y_true, y_pred in parts:
            scored = self.metrics(y_true, y_pred)
            metrics_by_split[split_name] = scored
            rows.append(
                {
                    "split": split_name,
                    "r2": round(scored["r2"], 4),
                    "rmse": round(scored["rmse"], 4),
                    "mae": round(scored["mae"], 4),
                }
            )
        table = pd.DataFrame(rows)
        train_r2 = float(metrics_by_split["train"]["r2"])
        val_r2 = float(metrics_by_split["val"]["r2"])
        gap = train_r2 - val_r2
        print("\n[Overfit] train / val / test:")
        print(table.to_string(index=False))
        self.print_overfit_check(model_name, train_r2, val_r2)
        if gap >= gap_limit:
            print(
                f"[Overfit] Порог сильного: gap ≥ {gap_limit}."
            )
        else:
            print(f"[Overfit] Gap < {gap_limit} (сильного переобучения нет).")
        if "test" in metrics_by_split:
            val_test = abs(
                metrics_by_split["val"]["r2"]
                - metrics_by_split["test"]["r2"]
            )
            print(
                f"[Overfit] |R²(val-test)|={val_test:.4f} "
                "(если близко — на тесте не подгонялся)"
            )
        return table

    def to_row(
        self,
        name: str,
        result: dict[str, float],
        *,
        r2_cv: str = "",
    ) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "model": name,
                    "r2_cv": r2_cv,
                    "r2_test": round(result["r2"], 4),
                    "rmse": round(result["rmse"], 4),
                    "mae": round(result["mae"], 4),
                    "mse": round(result["mse"], 4),
                    "mape": round(result["mape"], 4),
                    "msle": round(result["msle"], 4),
                }
            ]
        )
