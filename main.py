"""Домашняя работа №5 — регрессия Amount (Credit Card Fraud Detection)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, learning_curve, train_test_split, validation_curve

matplotlib.use("Agg")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from modules import (  # noqa: E402
    AmountDataset,
    DataVisualizer,
    ModelEvaluator,
    RegressorBench,
    estimator_step,
    make_regressor,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "output"
CURVE_SAMPLE = 8000


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def feature_scores(model: Any) -> np.ndarray | None:
    model = estimator_step(model)
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_)
    return None


def _limit_jobs(estimator: Any) -> Any:
    model = clone(estimator)
    if hasattr(model, "n_jobs"):
        try:
            model.set_params(n_jobs=1)
        except ValueError:
            pass
    wrapped = make_regressor(model)
    if hasattr(model, "n_estimators"):
        try:
            current = int(model.get_params().get("n_estimators", 80))
            wrapped.set_params(
                **{"estimator__n_estimators": min(current, 80)}
            )
        except (ValueError, TypeError):
            pass
    return wrapped


def subsample_cv(
    x: pd.DataFrame,
    y: pd.Series,
    *,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    if len(y) <= CURVE_SAMPLE:
        return x, y
    x_s, _, y_s, _ = train_test_split(
        x,
        y,
        train_size=CURVE_SAMPLE,
        random_state=random_state,
    )
    return x_s, y_s


def collect_learning_curves(
    bench: RegressorBench,
    x: pd.DataFrame,
    y: pd.Series,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    x_s, y_s = subsample_cv(x, y)
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name, template in bench.models.items():
        if name == "GradientBoosting":
            print("[LearningCurve] GradientBoosting — пропускаю (слишком долгий)")
            continue
        print(f"[LearningCurve] {name}")
        estimator = _limit_jobs(template)
        if hasattr(template, "n_estimators"):
            try:
                current = int(template.get_params().get("n_estimators", 80))
                estimator.set_params(
                    **{"estimator__n_estimators": min(current, 80)}
                )
            except (ValueError, TypeError):
                pass
        sizes, train, val = learning_curve(
            estimator,
            x_s,
            y_s,
            cv=kf,
            scoring="r2",
            train_sizes=np.linspace(0.25, 1.0, 4),
            n_jobs=1,
            shuffle=True,
            random_state=42,
        )
        gap = float(train.mean() - val.mean())
        flag = " → переобучение" if gap >= 0.08 else ""
        print(f"     gap train-val={gap:.3f}{flag}")
        curves[name] = (sizes, train, val)
    return curves


def collect_validation_curve(
    model: Any,
    x: pd.DataFrame,
    y: pd.Series,
    *,
    name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    x_s, y_s = subsample_cv(x, y)
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    if name in {"ExtraTrees", "RandomForest", "LightGBM", "XGBoost", "GradientBoosting"}:
        param = "estimator__n_estimators"
        grid = np.array([50, 100, 150, 200, 300])
    else:
        param = "estimator__max_depth"
        grid = np.array([2, 4, 6, 8, 10])
    estimator = _limit_jobs(model)
    print(f"[ValCurve] {name} vs {param}")
    train, val = validation_curve(
        estimator,
        x_s,
        y_s,
        param_name=param,
        param_range=grid,
        cv=kf,
        scoring="r2",
        n_jobs=1,
    )
    return grid, train, val, param


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    evaluator = ModelEvaluator()
    bench = RegressorBench()
    viz = DataVisualizer(OUT)

    section("1. Датасет Credit Card Fraud Detection")
    dataset = AmountDataset(DATA)
    frame = dataset.load()
    print(frame[["Time", "Amount", "Class"]].describe().to_string())
    print(
        "\n[Примечание] Class не идёт в признаки — это метка мошенничества, "
        "с Amount сильно связана (утечка). Обучаю на log1p(Amount)."
    )
    split = dataset.prepare(frame)
    viz.plot_target_distribution(frame["Amount"])

    section("2. Пять регрессоров")
    print("Будет использоваться: GradientBoosting, LightGBM, XGBoost, ExtraTrees, RandomForest.")
    bench.build()

    section("3. Сравнение через KFold(5)")
    print("Test пока не трогаю. Выбираю по R².")
    print("На каждом фолде снимаю R² train и R² val — метрика переобучения.")
    fold_r2, fold_rmse = bench.cross_validate(split.x_cv, split.y_cv)
    cv_table = evaluator.cv_table(
        fold_r2,
        fold_rmse,
        fold_r2_train=bench.fold_r2_train,
    )
    viz.plot_cv_r2(cv_table)

    section("3b. KFold: проверка на переобучение")
    cv_overfit = evaluator.cv_overfit_report(bench.fold_r2_train, fold_r2)

    section("4. Paired t-test и выбор модели")
    best_name = evaluator.pick_best(fold_r2)
    evaluator.print_overfit_check(
        best_name,
        float(bench.fold_r2_train[best_name].mean()),
        float(fold_r2[best_name].mean()),
    )

    section("5. Learning curves (переобучение)")
    curves = collect_learning_curves(bench, split.x_cv, split.y_cv)
    viz.plot_learning_curves(curves)

    section("6. Optuna и Hyperopt на train (без test)")
    print("GridSearch не использую — кручу нормальные диапазоны.")
    bench.tune(
        best_name,
        split.x_train,
        split.y_train,
        split.x_val,
        split.y_val,
    )
    if bench.optuna_result and bench.hyperopt_result:
        viz.plot_tuner_history(
            bench.optuna_result.history,
            bench.hyperopt_result.history,
        )
    bench.fit_one(
        best_name,
        split.x_train,
        split.y_train,
        split.x_val,
        split.y_val,
    )

    section("7. Переобучение: train vs val")
    train_pred = bench.predict(best_name, split.x_train)
    val_pred = bench.predict(best_name, split.x_val)
    overfit_val = evaluator.overfit_table(
        y_train=split.y_train,
        p_train=train_pred,
        y_val=split.y_val,
        p_val=val_pred,
        model_name=best_name,
    )
    viz.plot_overfit_gap(overfit_val, filename="overfit_gap_val.png")

    section("8. Validation curve и история бустинга")
    grid, tr_sc, va_sc, param = collect_validation_curve(
        bench.models[best_name],
        split.x_cv,
        split.y_cv,
        name=best_name,
    )
    viz.plot_validation_curve(
        grid,
        tr_sc,
        va_sc,
        param_name=param,
        title=f"Validation curve: {best_name} / {param}",
    )
    if bench.evals_result:
        viz.plot_boosting_history(bench.evals_result)
    elif "LightGBM" in bench.models and best_name not in {"LightGBM", "XGBoost"}:
        print("[Boosting] Лучшая не бустинг — историю рисую на LightGBM")
        bench.fit_one(
            "LightGBM",
            split.x_train,
            split.y_train,
            split.x_val,
            split.y_val,
        )
        if bench.evals_result:
            viz.plot_boosting_history(bench.evals_result)
        bench.fit_one(
            best_name,
            split.x_train,
            split.y_train,
            split.x_val,
            split.y_val,
        )

    section("9. Тест — один раз")
    rows: list[pd.DataFrame] = []
    pred_by_model: dict[str, np.ndarray] = {}
    for name in bench.models:
        if name != best_name:
            bench.fit_one(
                name,
                split.x_train,
                split.y_train,
                split.x_val,
                split.y_val,
            )
        y_pred = bench.predict(name, split.x_test)
        pred_by_model[name] = y_pred
        scored = evaluator.print_report(
            split.y_test,
            y_pred,
            title=f"{name} (test)",
        )
        r2_cv = f"{fold_r2[name].mean():.4f} ± {fold_r2[name].std():.4f}"
        rows.append(evaluator.to_row(name, scored, r2_cv=r2_cv))

    summary = pd.concat(rows, ignore_index=True)
    print("\nИтоговая таблица на тесте:")
    print(summary.to_string(index=False))

    section("10. Переобучение на тесте (после выбора)")
    overfit_full = evaluator.overfit_table(
        y_train=split.y_train,
        p_train=bench.predict(best_name, split.x_train),
        y_val=split.y_val,
        p_val=bench.predict(best_name, split.x_val),
        y_test=split.y_test,
        p_test=pred_by_model[best_name],
        model_name=best_name,
    )
    viz.plot_overfit_gap(overfit_full)

    section("11. Визуализация")
    best_row = summary[summary["model"] == best_name].iloc[0]
    paths = [
        viz.plot_metrics_comparison(summary),
        viz.plot_pred_vs_true(
            split.y_test,
            pred_by_model[best_name],
            title=f"Прогноз vs факт: {best_name}",
        ),
        viz.plot_residuals(
            split.y_test,
            pred_by_model[best_name],
            title=f"Остатки: {best_name}",
        ),
    ]
    scores = feature_scores(bench.fitted[best_name])
    if scores is not None:
        paths.append(
            viz.plot_feature_importance(
                scores,
                split.feature_names,
                title=f"Важность признаков: {best_name}",
            )
        )

    section("Итог")
    print("ДЗ №5: регрессия Amount, датасет Credit Card Fraud Detection")
    print("Регрессоры: GradientBoosting, LightGBM, XGBoost, ExtraTrees, RandomForest")
    print(f"Лучшая модель: {best_name}")
    print("Выбирал по R² (5 фолдов). Если t-test незначим — брал проще.")
    print(f"Параметры крутил через Optuna и Hyperopt, взял {bench.tune_source}.")
    print(f"Параметры: {bench.best_params}")
    best_cv_gap = float(
        bench.fold_r2_train[best_name].mean() - fold_r2[best_name].mean()
    )
    print(
        f"KFold overfit ({best_name}): "
        f"R² train={bench.fold_r2_train[best_name].mean():.3f}, "
        f"val={fold_r2[best_name].mean():.3f}, "
        f"разрыв={best_cv_gap:.3f}"
    )
    print(
        f"R²(test)={best_row['r2_test']:.4f}, "
        f"RMSE={best_row['rmse']:.4f}, "
        f"MAE={best_row['mae']:.4f}"
    )
    print("Графики:")
    for path in sorted(OUT.glob("*.png")):
        print(f"  • {path.name}")


if __name__ == "__main__":
    main()
