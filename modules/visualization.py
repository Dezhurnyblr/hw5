"""Графики регрессии в output/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class DataVisualizer:
    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sns.set_theme(style="whitegrid", context="notebook")

    def _save(self, fig: plt.Figure, name: str) -> Path:
        path = self.output_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Сохранено: {path}")
        return path

    def plot_target_distribution(
        self,
        y: Any,
        *,
        filename: str = "amount_distribution.png",
    ) -> Path:
        y_arr = np.asarray(y, dtype=float)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].hist(y_arr, bins=60, color="steelblue", edgecolor="white")
        axes[0].set_title("Amount: распределение")
        axes[0].set_xlabel("Amount")
        axes[1].hist(
            np.log1p(y_arr),
            bins=60,
            color="darkorange",
            edgecolor="white",
        )
        axes[1].set_title("log1p(Amount)")
        axes[1].set_xlabel("log1p(Amount)")
        return self._save(fig, filename)

    def plot_cv_r2(
        self,
        table: pd.DataFrame,
        *,
        filename: str = "cv_r2.png",
    ) -> Path:
        data = table.sort_values("r2_mean", ascending=False)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(
            data["model"],
            data["r2_mean"],
            yerr=data["r2_std"],
            capsize=4,
            color="steelblue",
        )
        ax.set_title("R², KFold(5), mean ± std")
        ax.set_ylabel("R²")
        ax.tick_params(axis="x", rotation=15)
        return self._save(fig, filename)

    def plot_metrics_comparison(
        self,
        summary: pd.DataFrame,
        *,
        filename: str = "metrics_comparison.png",
    ) -> Path:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        order = summary.sort_values("r2_test", ascending=False)
        axes[0].bar(order["model"], order["r2_test"], color="seagreen")
        axes[0].set_title("R² на тесте")
        axes[0].tick_params(axis="x", rotation=15)
        axes[1].bar(order["model"], order["rmse"], color="coral")
        axes[1].set_title("RMSE на тесте (меньше лучше)")
        axes[1].tick_params(axis="x", rotation=15)
        return self._save(fig, filename)

    def plot_pred_vs_true(
        self,
        y_true: Any,
        y_pred: Any,
        *,
        title: str,
        filename: str = "pred_vs_true.png",
        max_points: int = 5000,
    ) -> Path:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        if len(y_true) > max_points:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(y_true), size=max_points, replace=False)
            y_true = y_true[idx]
            y_pred = y_pred[idx]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(y_true, y_pred, s=8, alpha=0.35, color="steelblue")
        lo = min(y_true.min(), y_pred.min())
        hi = max(y_true.max(), y_pred.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.5, label="идеал")
        ax.set_xlabel("Факт Amount")
        ax.set_ylabel("Прогноз Amount")
        ax.set_title(title)
        ax.legend()
        return self._save(fig, filename)

    def plot_residuals(
        self,
        y_true: Any,
        y_pred: Any,
        *,
        title: str,
        filename: str = "residuals.png",
        max_points: int = 5000,
    ) -> Path:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        resid = y_true - y_pred
        if len(y_true) > max_points:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(y_true), size=max_points, replace=False)
            y_pred = y_pred[idx]
            resid = resid[idx]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(y_pred, resid, s=8, alpha=0.35, color="purple")
        ax.axhline(0, color="red", ls="--", lw=1)
        ax.set_xlabel("Прогноз")
        ax.set_ylabel("Остаток (факт − прогноз)")
        ax.set_title(title)
        return self._save(fig, filename)

    def plot_learning_curves(
        self,
        curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        *,
        filename: str = "learning_curves.png",
    ) -> Path:
        n = len(curves)
        cols = min(3, max(n, 1))
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.5 * rows))
        axes_arr = np.atleast_1d(axes).ravel()
        for ax, (name, (sizes, train, val)) in zip(axes_arr, curves.items()):
            ax.plot(sizes, train.mean(axis=1), "o-", label="train")
            ax.plot(sizes, val.mean(axis=1), "o-", label="val")
            ax.fill_between(
                sizes,
                train.mean(axis=1) - train.std(axis=1),
                train.mean(axis=1) + train.std(axis=1),
                alpha=0.15,
            )
            ax.fill_between(
                sizes,
                val.mean(axis=1) - val.std(axis=1),
                val.mean(axis=1) + val.std(axis=1),
                alpha=0.15,
            )
            ax.set_title(name)
            ax.set_xlabel("train size")
            ax.set_ylabel("R²")
            ax.legend(fontsize=8)
        for ax in axes_arr[n:]:
            ax.axis("off")
        fig.suptitle("Learning curves (R²)", y=1.02)
        return self._save(fig, filename)

    def plot_validation_curve(
        self,
        grid: np.ndarray,
        train: np.ndarray,
        val: np.ndarray,
        *,
        param_name: str,
        title: str,
        filename: str = "validation_curve.png",
    ) -> Path:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(grid, train.mean(axis=1), "o-", label="train")
        ax.plot(grid, val.mean(axis=1), "o-", label="val")
        ax.set_xlabel(param_name)
        ax.set_ylabel("R²")
        ax.set_title(title)
        ax.legend()
        return self._save(fig, filename)

    def plot_overfit_gap(
        self,
        table: pd.DataFrame,
        *,
        filename: str = "overfit_gap.png",
    ) -> Path:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(table["split"], table["r2"], "o-", label="R²")
        ax.set_ylabel("R²")
        ax.set_title("Переобучение: train / val / test")
        ax.legend()
        return self._save(fig, filename)

    def plot_tuner_history(
        self,
        optuna_hist: list[float],
        hyperopt_hist: list[float],
        *,
        filename: str = "tuner_history.png",
    ) -> Path:
        fig, ax = plt.subplots(figsize=(7, 4))
        if optuna_hist:
            ax.plot(
                np.maximum.accumulate(optuna_hist),
                label="Optuna best-so-far",
            )
        if hyperopt_hist:
            ax.plot(
                np.maximum.accumulate(hyperopt_hist),
                label="Hyperopt best-so-far",
            )
        ax.set_xlabel("trial")
        ax.set_ylabel("R²")
        ax.set_title("История тюнинга")
        ax.legend()
        return self._save(fig, filename)

    def plot_feature_importance(
        self,
        scores: np.ndarray,
        feature_names: tuple[str, ...],
        *,
        title: str,
        filename: str = "feature_importance.png",
        top_k: int = 15,
    ) -> Path:
        order = np.argsort(scores)[::-1][:top_k]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(
            [feature_names[i] for i in order][::-1],
            scores[order][::-1],
            color="teal",
        )
        ax.set_title(title)
        ax.set_xlabel("importance")
        return self._save(fig, filename)

    def plot_boosting_history(
        self,
        evals: dict[str, Any],
        *,
        filename: str = "boosting_history.png",
    ) -> Path:
        fig, ax = plt.subplots(figsize=(7, 4))
        plotted = False
        for set_name, metrics in evals.items():
            for metric_name, values in metrics.items():
                ax.plot(values, label=f"{set_name}/{metric_name}")
                plotted = True
        if not plotted:
            ax.text(0.5, 0.5, "нет истории", ha="center", va="center")
        ax.set_title("Бустинг: early stopping на val")
        ax.set_xlabel("iteration")
        ax.legend(fontsize=8)
        return self._save(fig, filename)
