"""Optuna и Hyperopt для регрессии (метрика R²)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import optuna
import pandas as pd
from hyperopt import STATUS_OK, Trials, fmin, space_eval, tpe
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, train_test_split

from modules.search_space import cast_params, hyperopt_space, suggest_optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

from modules.preprocessing import model_params

TUNE_SAMPLE = 25000
TUNE_FOLDS = 5
OPTUNA_TRIALS = {
    "RandomForest": 45,
    "ExtraTrees": 45,
    "GradientBoosting": 40,
    "LightGBM": 50,
    "XGBoost": 50,
}
HYPEROPT_TRIALS = {
    "RandomForest": 35,
    "ExtraTrees": 35,
    "GradientBoosting": 30,
    "LightGBM": 40,
    "XGBoost": 40,
}


@dataclass
class TuneResult:
    source: str
    params: dict[str, Any]
    cv_r2: float
    history: list[float] = field(default_factory=list)


class BayesianTuner:
    def __init__(
        self,
        make_model: Callable[[], Any],
        fit_model: Callable[..., Any],
        *,
        is_boosting: bool,
        random_state: int = 42,
    ) -> None:
        self.make_model = make_model
        self.fit_model = fit_model
        self.is_boosting = is_boosting
        self.random_state = random_state

    def subsample(
        self,
        x: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[pd.DataFrame, pd.Series]:
        if len(y) <= TUNE_SAMPLE:
            return x, y
        x_s, _, y_s, _ = train_test_split(
            x,
            y,
            train_size=TUNE_SAMPLE,
            random_state=self.random_state,
        )
        return x_s, y_s

    def cv_r2(
        self,
        params: dict[str, Any],
        x: pd.DataFrame,
        y: pd.Series,
        *,
        trial: optuna.Trial | None = None,
    ) -> float:
        kf = KFold(
            n_splits=TUNE_FOLDS,
            shuffle=True,
            random_state=self.random_state,
        )
        scores: list[float] = []
        for fold_i, (train_idx, val_idx) in enumerate(kf.split(x)):
            model = self.make_model()
            model.set_params(**model_params(params))
            x_tr = x.iloc[train_idx]
            y_tr = y.iloc[train_idx]
            x_va = x.iloc[val_idx]
            y_va = y.iloc[val_idx]
            if self.is_boosting:
                model = self.fit_model(model, x_tr, y_tr, x_va, y_va)
            else:
                model.fit(x_tr, y_tr)
            pred = model.predict(x_va)
            scores.append(float(r2_score(y_va, pred)))
            if trial is not None:
                trial.report(float(np.mean(scores)), step=fold_i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return float(np.mean(scores))

    def run_optuna(
        self,
        name: str,
        x: pd.DataFrame,
        y: pd.Series,
    ) -> TuneResult:
        n_trials = OPTUNA_TRIALS[name]
        x_s, y_s = self.subsample(x, y)
        history: list[float] = []

        def objective(trial: optuna.Trial) -> float:
            params = suggest_optuna(trial, name)
            score = self.cv_r2(params, x_s, y_s, trial=trial)
            history.append(score)
            return score

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=4),
        )
        print(
            f"[Optuna] {name}: trials={n_trials}, sample={len(y_s)}, "
            "metric=R²"
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best = cast_params(dict(study.best_params))
        print(f"[Optuna] best R²={study.best_value:.4f}, params={best}")
        return TuneResult(
            source="Optuna",
            params=best,
            cv_r2=float(study.best_value),
            history=history,
        )

    def run_hyperopt(
        self,
        name: str,
        x: pd.DataFrame,
        y: pd.Series,
    ) -> TuneResult:
        n_trials = HYPEROPT_TRIALS[name]
        x_s, y_s = self.subsample(x, y)
        space = hyperopt_space(name)
        history: list[float] = []

        def objective(raw: dict[str, Any]) -> dict[str, Any]:
            params = cast_params(raw)
            score = self.cv_r2(params, x_s, y_s)
            history.append(score)
            return {"loss": -score, "status": STATUS_OK}

        print(
            f"[Hyperopt] {name}: trials={n_trials}, sample={len(y_s)}, "
            "metric=R²"
        )
        trials = Trials()
        best_raw = fmin(
            fn=objective,
            space=space,
            algo=tpe.suggest,
            max_evals=n_trials,
            trials=trials,
            rstate=np.random.default_rng(self.random_state),
            show_progressbar=False,
        )
        best = cast_params(space_eval(space, best_raw))
        best_score = float(-min(t["result"]["loss"] for t in trials.trials))
        print(f"[Hyperopt] best R²={best_score:.4f}, params={best}")
        return TuneResult(
            source="Hyperopt",
            params=best,
            cv_r2=best_score,
            history=history,
        )

    def pick_better(
        self,
        optuna_result: TuneResult,
        hyperopt_result: TuneResult,
        name: str,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> TuneResult:
        """Финальный выбор тюнера по R² на val."""
        scores: dict[str, float] = {}
        for result in (optuna_result, hyperopt_result):
            model = self.make_model()
            model.set_params(**model_params(result.params))
            if self.is_boosting:
                model = self.fit_model(
                    model, x_train, y_train, x_val, y_val
                )
            else:
                model.fit(x_train, y_train)
            pred = model.predict(x_val)
            scores[result.source] = float(r2_score(y_val, pred))
            print(
                f"[Tuner] {result.source} на val: "
                f"R²={scores[result.source]:.4f}"
            )
        if scores["Optuna"] >= scores["Hyperopt"]:
            winner = optuna_result
        else:
            winner = hyperopt_result
        print(
            f"[Tuner] {name}: победил {winner.source} "
            f"(val R²={scores[winner.source]:.4f})"
        )
        return winner
