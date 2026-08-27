"""Модули для домашки 5 (регрессия)."""

from .datasets import AmountDataset, SplitResult
from .evaluation import ModelEvaluator, diagnose_overfitting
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
]
