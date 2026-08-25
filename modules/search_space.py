"""Диапазоны гиперпараметров для Optuna и Hyperopt."""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
from hyperopt import hp

INT_KEYS = {
    "n_estimators",
    "max_depth",
    "min_samples_leaf",
    "min_samples_split",
    "num_leaves",
    "min_child_samples",
    "min_child_weight",
    "max_leaf_nodes",
    "subsample_freq",
}


def cast_params(params: dict[str, Any]) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for key, value in params.items():
        if key in INT_KEYS and value is not None:
            clean[key] = int(value)
        else:
            clean[key] = value
    return clean


def suggest_optuna(trial: optuna.Trial, name: str) -> dict[str, Any]:
    if name == "RandomForest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 400),
            "max_depth": trial.suggest_int("max_depth", 6, 32),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
            "max_features": trial.suggest_float("max_features", 0.2, 1.0),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 32, 512),
            "min_impurity_decrease": trial.suggest_float(
                "min_impurity_decrease", 0.0, 0.05
            ),
            "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        }
    if name == "ExtraTrees":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 400),
            "max_depth": trial.suggest_int("max_depth", 6, 32),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
            "max_features": trial.suggest_float("max_features", 0.2, 1.0),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 32, 512),
            "min_impurity_decrease": trial.suggest_float(
                "min_impurity_decrease", 0.0, 0.05
            ),
            "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
        }
    if name == "GradientBoosting":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 300),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.25, log=True
            ),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 40),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
            "min_impurity_decrease": trial.suggest_float(
                "min_impurity_decrease", 0.0, 0.05
            ),
        }
    if name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 700),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.25, log=True
            ),
            "num_leaves": trial.suggest_int("num_leaves", 16, 128),
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 5, 100
            ),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": trial.suggest_int("subsample_freq", 1, 7),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.4, 1.0
            ),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-8, 10.0, log=True
            ),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
        }
    # XGBoost
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 700),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.25, log=True
        ),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 30),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.4, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
    }


def hyperopt_space(name: str) -> dict[str, Any]:
    if name == "RandomForest":
        return {
            "n_estimators": hp.quniform("n_estimators", 80, 400, 10),
            "max_depth": hp.quniform("max_depth", 6, 32, 1),
            "min_samples_leaf": hp.quniform("min_samples_leaf", 1, 30, 1),
            "min_samples_split": hp.quniform("min_samples_split", 2, 30, 1),
            "max_features": hp.uniform("max_features", 0.2, 1.0),
            "max_leaf_nodes": hp.quniform("max_leaf_nodes", 32, 512, 8),
            "min_impurity_decrease": hp.uniform("min_impurity_decrease", 0.0, 0.05),
            "bootstrap": hp.choice("bootstrap", [True, False]),
        }
    if name == "ExtraTrees":
        return {
            "n_estimators": hp.quniform("n_estimators", 80, 400, 10),
            "max_depth": hp.quniform("max_depth", 6, 32, 1),
            "min_samples_leaf": hp.quniform("min_samples_leaf", 1, 30, 1),
            "min_samples_split": hp.quniform("min_samples_split", 2, 30, 1),
            "max_features": hp.uniform("max_features", 0.2, 1.0),
            "max_leaf_nodes": hp.quniform("max_leaf_nodes", 32, 512, 8),
            "min_impurity_decrease": hp.uniform("min_impurity_decrease", 0.0, 0.05),
            "bootstrap": hp.choice("bootstrap", [True, False]),
        }
    if name == "GradientBoosting":
        return {
            "n_estimators": hp.quniform("n_estimators", 80, 300, 10),
            "learning_rate": hp.loguniform(
                "learning_rate", np.log(0.01), np.log(0.25)
            ),
            "max_depth": hp.quniform("max_depth", 2, 8, 1),
            "min_samples_leaf": hp.quniform("min_samples_leaf", 1, 40, 1),
            "min_samples_split": hp.quniform("min_samples_split", 2, 30, 1),
            "subsample": hp.uniform("subsample", 0.5, 1.0),
            "max_features": hp.uniform("max_features", 0.3, 1.0),
            "min_impurity_decrease": hp.uniform(
                "min_impurity_decrease", 0.0, 0.05
            ),
        }
    if name == "LightGBM":
        return {
            "n_estimators": hp.quniform("n_estimators", 150, 700, 10),
            "learning_rate": hp.loguniform(
                "learning_rate", np.log(0.01), np.log(0.25)
            ),
            "num_leaves": hp.quniform("num_leaves", 16, 128, 1),
            "max_depth": hp.quniform("max_depth", 3, 14, 1),
            "min_child_samples": hp.quniform("min_child_samples", 5, 100, 1),
            "subsample": hp.uniform("subsample", 0.5, 1.0),
            "subsample_freq": hp.quniform("subsample_freq", 1, 7, 1),
            "colsample_bytree": hp.uniform("colsample_bytree", 0.4, 1.0),
            "reg_alpha": hp.loguniform("reg_alpha", np.log(1e-8), np.log(10.0)),
            "reg_lambda": hp.loguniform(
                "reg_lambda", np.log(1e-8), np.log(10.0)
            ),
            "min_split_gain": hp.uniform("min_split_gain", 0.0, 1.0),
        }
    return {
        "n_estimators": hp.quniform("n_estimators", 150, 700, 10),
        "learning_rate": hp.loguniform(
            "learning_rate", np.log(0.01), np.log(0.25)
        ),
        "max_depth": hp.quniform("max_depth", 3, 12, 1),
        "min_child_weight": hp.quniform("min_child_weight", 1, 30, 1),
        "subsample": hp.uniform("subsample", 0.5, 1.0),
        "colsample_bytree": hp.uniform("colsample_bytree", 0.4, 1.0),
        "colsample_bylevel": hp.uniform("colsample_bylevel", 0.4, 1.0),
        "reg_alpha": hp.loguniform("reg_alpha", np.log(1e-8), np.log(10.0)),
        "reg_lambda": hp.loguniform("reg_lambda", np.log(1e-8), np.log(10.0)),
        "gamma": hp.uniform("gamma", 0.0, 5.0),
    }
