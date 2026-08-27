"""Пять регрессоров из ДЗ №5 + CV / тюнинг."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import (
    LGBMRegressor,
    early_stopping,
    log_evaluation,
    record_evaluation,
)
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from xgboost import XGBRegressor

from modules.tuning import BayesianTuner, TuneResult

N_SPLITS = 5
CV_SAMPLE = 25000
EARLY_STOPPING_ROUNDS = 40


def estimator_step(model: Any) -> Any:
    return model


class RegressorBench:
    """
    5 регрессоров из списка ДЗ:
    Gradient Boosting, LGBM, XGBoost, Extra Trees, Random Forest.
    """

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.models: dict[str, Any] = {}
        self.fitted: dict[str, Any] = {}
        self.fold_r2: dict[str, np.ndarray] = {}
        self.fold_r2_train: dict[str, np.ndarray] = {}
        self.fold_rmse: dict[str, np.ndarray] = {}
        self.best_params: dict[str, Any] | None = None
        self.tune_source: str | None = None
        self.evals_result: dict[str, Any] | None = None
        self.optuna_result: TuneResult | None = None
        self.hyperopt_result: TuneResult | None = None

    def _make_models(self) -> dict[str, Any]:
        seed = self.random_state
        return {
            "GradientBoosting": GradientBoostingRegressor(
                n_estimators=80,
                learning_rate=0.1,
                max_depth=3,
                subsample=0.7,
                random_state=seed,
            ),
            "LightGBM": LGBMRegressor(
                n_estimators=250,
                learning_rate=0.05,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                n_jobs=-1,
                random_state=seed,
                verbosity=-1,
            ),
            "XGBoost": XGBRegressor(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=-1,
                random_state=seed,
                objective="reg:squarederror",
            ),
            "ExtraTrees": ExtraTreesRegressor(
                n_estimators=100,
                n_jobs=-1,
                random_state=seed,
                max_features="sqrt",
            ),
            "RandomForest": RandomForestRegressor(
                n_estimators=100,
                n_jobs=-1,
                random_state=seed,
                max_features="sqrt",
            ),
        }

    def build(self) -> dict[str, Any]:
        self.models = self._make_models()
        print("[RegressorBench] 5 регрессоров из ДЗ №5:")
        print("  GradientBoosting — sklearn GBR")
        print("  LightGBM         — LGBMRegressor")
        print("  XGBoost          — экстремальный градиентный бустинг")
        print("  ExtraTrees       — ExtraTreesRegressor")
        print("  RandomForest     — RandomForestRegressor")
        return self.models

    def cross_validate(
        self,
        x: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """KFold(5): R²/RMSE на val + R² на train (для метрики переобучения)."""
        if len(y) > CV_SAMPLE:
            x, _, y, _ = train_test_split(
                x,
                y,
                train_size=CV_SAMPLE,
                random_state=self.random_state,
            )
            print(f"[CV] sample={CV_SAMPLE} (ускорение сравнения моделей)")
        kf = KFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=self.random_state,
        )
        self.fold_r2 = {}
        self.fold_r2_train = {}
        self.fold_rmse = {}
        print(f"[CV] KFold({N_SPLITS}), shuffle=True, метрика выбора = R²")
        for name, template in self.models.items():
            r2_scores: list[float] = []
            r2_train_scores: list[float] = []
            rmse_scores: list[float] = []
            print(f"[CV] {name} ...")
            for fold_i, (train_idx, val_idx) in enumerate(kf.split(x), start=1):
                model = clone(template)
                x_tr = x.iloc[train_idx]
                y_tr = y.iloc[train_idx]
                x_va = x.iloc[val_idx]
                y_va = y.iloc[val_idx]
                if name in {"LightGBM", "XGBoost"}:
                    model = self._fit_boosting(
                        name,
                        model,
                        x_tr,
                        y_tr,
                        x_va,
                        y_va,
                        record=False,
                    )
                else:
                    model.fit(x_tr, y_tr)
                pred_tr = model.predict(x_tr)
                pred_va = model.predict(x_va)
                r2_tr = float(r2_score(y_tr, pred_tr))
                r2_va = float(r2_score(y_va, pred_va))
                r2_train_scores.append(r2_tr)
                r2_scores.append(r2_va)
                rmse_scores.append(
                    float(np.sqrt(mean_squared_error(y_va, pred_va)))
                )
                print(
                    f"     fold {fold_i}/{N_SPLITS}: "
                    f"R² train={r2_tr:.4f}, val={r2_va:.4f}, "
                    f"gap={r2_tr - r2_va:.4f}"
                )
            self.fold_r2[name] = np.asarray(r2_scores)
            self.fold_r2_train[name] = np.asarray(r2_train_scores)
            self.fold_rmse[name] = np.asarray(rmse_scores)
            gap_mean = float(
                self.fold_r2_train[name].mean() - self.fold_r2[name].mean()
            )
            print(
                f"     mean R² val={self.fold_r2[name].mean():.4f} "
                f"± {self.fold_r2[name].std():.4f}, "
                f"RMSE={self.fold_rmse[name].mean():.2f}, "
                f"gap train-val={gap_mean:.4f}"
            )
        return self.fold_r2, self.fold_rmse

    def fit_one(
        self,
        name: str,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
    ) -> Any:
        model = clone(self.models[name])
        print(f"[RegressorBench] Обучение: {name}")
        # sklearn GBR на полном train слишком долгий — режу выборку.
        if name == "GradientBoosting" and len(y_train) > 50000:
            x_train, _, y_train, _ = train_test_split(
                x_train,
                y_train,
                train_size=50000,
                random_state=self.random_state,
            )
            print(f"[RegressorBench] GBR train sample=50000")
        if (
            name in {"LightGBM", "XGBoost"}
            and x_val is not None
            and y_val is not None
        ):
            model = self._fit_boosting(
                name, model, x_train, y_train, x_val, y_val
            )
        else:
            model.fit(x_train, y_train)
        self.fitted[name] = model
        return model

    def predict(self, name: str, x: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.fitted[name].predict(x), dtype=float)

    def tune(
        self,
        name: str,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> dict[str, Any]:
        is_boosting = name in {"LightGBM", "XGBoost"}
        tuner = BayesianTuner(
            make_model=lambda: clone(self.models[name]),
            fit_model=lambda model, x_tr, y_tr, x_va, y_va: (
                self._fit_boosting(
                    name, model, x_tr, y_tr, x_va, y_va, record=False
                )
            ),
            is_boosting=is_boosting,
            random_state=self.random_state,
        )
        self.optuna_result = tuner.run_optuna(name, x_train, y_train)
        self.hyperopt_result = tuner.run_hyperopt(name, x_train, y_train)
        winner = tuner.pick_better(
            self.optuna_result,
            self.hyperopt_result,
            name,
            x_train,
            y_train,
            x_val,
            y_val,
        )
        self.best_params = dict(winner.params)
        self.tune_source = winner.source
        best = clone(self.models[name])
        best.set_params(**self.best_params)
        self.models[name] = best
        print(f"[Tuner] Итог: {self.tune_source}, params={self.best_params}")
        return self.best_params

    def _fit_boosting(
        self,
        name: str,
        model: Any,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
        *,
        record: bool = True,
    ) -> Any:
        if name == "LightGBM":
            evals: dict[str, Any] = {}
            callbacks = [
                early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
                log_evaluation(0),
                record_evaluation(evals),
            ]
            model.fit(
                x_train,
                y_train,
                eval_X=x_val,
                eval_y=y_val,
                eval_metric="l2",
                callbacks=callbacks,
            )
            if record:
                self.evals_result = evals
            return model

        model.set_params(early_stopping_rounds=EARLY_STOPPING_ROUNDS)
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            verbose=False,
        )
        if record and hasattr(model, "evals_result"):
            self.evals_result = model.evals_result()
        return model
