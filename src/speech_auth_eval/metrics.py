"""Binary score evaluation with explicit score orientation and thresholding."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass(frozen=True)
class EvaluationResult:
    """Summary metrics for a binary detector.

    All threshold-dependent metrics use ``decision_threshold``. Scores must be
    oriented so that larger values indicate the positive class.
    """

    samples: int
    positives: int
    negatives: int
    roc_auc: float
    eer: float
    eer_threshold: float
    decision_threshold: float
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def _as_binary_array(labels: Iterable[int | bool]) -> np.ndarray:
    values = np.asarray(list(labels))
    if values.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if values.size == 0:
        raise ValueError("labels cannot be empty")
    unique = np.unique(values)
    if not np.all(np.isin(unique, [0, 1, False, True])):
        raise ValueError("labels must be binary values encoded as 0 and 1")
    values = values.astype(np.int8)
    if np.unique(values).size != 2:
        raise ValueError("evaluation requires at least one sample from each class")
    return values


def _as_score_array(scores: Iterable[float], expected_size: int) -> np.ndarray:
    values = np.asarray(list(scores), dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if values.size != expected_size:
        raise ValueError("labels and scores must have the same length")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must contain only finite values")
    return values


def equal_error_rate(
    labels: Iterable[int | bool], scores: Iterable[float]
) -> tuple[float, float]:
    """Return EER and its score threshold.

    The operating point is linearly interpolated where false-accept and
    false-reject rates cross. If no numeric crossing is available, the closest
    sampled ROC point is used.
    """

    y_true = _as_binary_array(labels)
    y_score = _as_score_array(scores, y_true.size)
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr
    difference = fpr - fnr

    exact = np.flatnonzero(np.isclose(difference, 0.0, atol=1e-12))
    if exact.size:
        index = int(exact[0])
        return float((fpr[index] + fnr[index]) / 2.0), float(thresholds[index])

    crossings = np.flatnonzero(difference[:-1] * difference[1:] < 0)
    if crossings.size:
        left = int(crossings[0])
        right = left + 1
        denominator = difference[left] - difference[right]
        weight = difference[left] / denominator
        eer = fpr[left] + weight * (fpr[right] - fpr[left])
        threshold = thresholds[left] + weight * (thresholds[right] - thresholds[left])
        return float(eer), float(threshold)

    index = int(np.argmin(np.abs(difference)))
    return float((fpr[index] + fnr[index]) / 2.0), float(thresholds[index])


def evaluate_scores(
    labels: Iterable[int | bool],
    scores: Iterable[float],
    *,
    threshold: float | None = None,
) -> EvaluationResult:
    """Evaluate oriented binary scores.

    When ``threshold`` is omitted, the EER threshold is used. For final model
    reporting, callers should normally pass a threshold selected on a separate
    development set.
    """

    y_true = _as_binary_array(labels)
    y_score = _as_score_array(scores, y_true.size)
    eer, eer_threshold = equal_error_rate(y_true, y_score)
    decision_threshold = eer_threshold if threshold is None else float(threshold)
    if not np.isfinite(decision_threshold):
        raise ValueError("threshold must be finite")
    predictions = (y_score >= decision_threshold).astype(np.int8)

    return EvaluationResult(
        samples=int(y_true.size),
        positives=int(y_true.sum()),
        negatives=int(y_true.size - y_true.sum()),
        roc_auc=float(roc_auc_score(y_true, y_score)),
        eer=float(eer),
        eer_threshold=float(eer_threshold),
        decision_threshold=float(decision_threshold),
        accuracy=float(accuracy_score(y_true, predictions)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, predictions)),
        precision=float(precision_score(y_true, predictions, zero_division=0)),
        recall=float(recall_score(y_true, predictions, zero_division=0)),
        f1=float(f1_score(y_true, predictions, zero_division=0)),
    )

