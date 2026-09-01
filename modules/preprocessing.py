"""Препроцессинг: StandardScaler + log1p(Amount) без утечки."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.preprocessing import StandardScaler


class AmountRegressor(RegressorMixin, BaseEstimator):
    """
    StandardScaler на признаках, обучение на log1p(Amount),
    predict возвращает исходный масштаб через expm1.
    """

    def __init__(self, estimator: Any | None = None) -> None:
        self.estimator = estimator

    def fit(
        self,
        x: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        *,
        eval_x: pd.DataFrame | np.ndarray | None = None,
        eval_y: pd.Series | np.ndarray | None = None,
        boosting_name: str | None = None,
        record_evals: bool = False,
    ) -> AmountRegressor:
        self.scaler_ = StandardScaler()
        x_scaled = self.scaler_.fit_transform(x)
        self.model_ = clone(self.estimator)
        y_log = np.log1p(np.asarray(y, dtype=float))

        if eval_x is not None and eval_y is not None and boosting_name:
            x_eval = self.scaler_.transform(eval_x)
            y_eval = np.log1p(np.asarray(eval_y, dtype=float))
            self.evals_result_: dict[str, Any] | None = self._fit_boosting(
                boosting_name,
                x_scaled,
                y_log,
                x_eval,
                y_eval,
                record=record_evals,
            )
        else:
            self.model_.fit(x_scaled, y_log)
            self.evals_result_ = None
        return self

    def predict(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        x_scaled = self.scaler_.transform(x)
        return np.expm1(self.model_.predict(x_scaled))

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {"estimator": self.estimator}

    def set_params(self, **params: Any) -> AmountRegressor:
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def _fit_boosting(
        self,
        name: str,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        *,
        record: bool,
    ) -> dict[str, Any] | None:
        from lightgbm import (
            early_stopping,
            log_evaluation,
            record_evaluation,
        )

        early_rounds = 40
        if name == "LightGBM":
            evals: dict[str, Any] = {}
            callbacks = [
                early_stopping(early_rounds, verbose=False),
                log_evaluation(0),
                record_evaluation(evals),
            ]
            self.model_.fit(
                x_train,
                y_train,
                eval_X=x_val,
                eval_y=y_val,
                eval_metric="l2",
                callbacks=callbacks,
            )
            return evals if record else None

        self.model_.set_params(early_stopping_rounds=early_rounds)
        self.model_.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            verbose=False,
        )
        if record and hasattr(self.model_, "evals_result"):
            return self.model_.evals_result()
        return None


def make_regressor(estimator: Any) -> AmountRegressor:
    return AmountRegressor(estimator=clone(estimator))


def model_params(params: dict[str, Any]) -> dict[str, Any]:
    return {f"estimator__{key}": value for key, value in params.items()}


def inner_model(fitted: Any) -> Any:
    if hasattr(fitted, "model_"):
        return fitted.model_
    if hasattr(fitted, "named_steps"):
        return fitted.named_steps["model"]
    return fitted
