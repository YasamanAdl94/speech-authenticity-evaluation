"""Evaluation tools for speech-authenticity systems."""

from .metrics import EvaluationResult, equal_error_rate, evaluate_scores

__all__ = ["EvaluationResult", "equal_error_rate", "evaluate_scores"]
__version__ = "0.1.0"

