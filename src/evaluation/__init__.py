"""
src.evaluation package

Exports:
- ModelEvaluator
- ThresholdOptimizer

Important:
- Do NOT import non-existent modules (e.g., evaluation.visualization).
"""
from .metrics import ModelEvaluator
from .threshold import ThresholdOptimizer

__all__ = ["ModelEvaluator", "ThresholdOptimizer"]
