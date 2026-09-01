"""Модули для домашки 5 (регрессия)."""

from .datasets import AmountDataset, SplitResult
from .evaluation import ModelEvaluator, diagnose_overfitting
from .preprocessing import inner_model, make_regressor, model_params
from .regressor import RegressorBench, estimator_step
from .visualization import DataVisualizer

__all__ = [
    "AmountDataset",
    "DataVisualizer",
    "ModelEvaluator",
    "RegressorBench",
    "SplitResult",
    "diagnose_overfitting",
    "estimator_step",
    "inner_model",
    "make_regressor",
    "model_params",
]
