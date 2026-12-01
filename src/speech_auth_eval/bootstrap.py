"""Deterministic stratified bootstrap intervals."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .metrics import evaluate_scores


def bootstrap_intervals(
    labels: Iterable[int | bool],
    scores: Iterable[float],
    *,
    resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    threshold: float | None = None,
) -> dict[str, dict[str, float]]:
    """Estimate percentile intervals using class-stratified resampling."""

    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    y_true = np.asarray(list(labels), dtype=np.int8)
    y_score = np.asarray(list(scores), dtype=np.float64)
    if y_true.shape != y_score.shape:
        raise ValueError("labels and scores must have the same shape")

    positive = np.flatnonzero(y_true == 1)
    negative = np.flatnonzero(y_true == 0)
    if not positive.size or not negative.size:
        raise ValueError("bootstrap requires both classes")

    rng = np.random.default_rng(seed)
    tracked = {name: [] for name in ("roc_auc", "eer", "f1", "balanced_accuracy")}
    for _ in range(resamples):
        indices = np.concatenate(
            [
                rng.choice(positive, size=positive.size, replace=True),
                rng.choice(negative, size=negative.size, replace=True),
            ]
        )
        rng.shuffle(indices)
        result = evaluate_scores(y_true[indices], y_score[indices], threshold=threshold)
        values = result.to_dict()
        for name in tracked:
            tracked[name].append(float(values[name]))

    alpha = (1.0 - confidence) / 2.0
    output: dict[str, dict[str, float]] = {}
    for name, values in tracked.items():
        array = np.asarray(values)
        output[name] = {
            "lower": float(np.quantile(array, alpha)),
            "upper": float(np.quantile(array, 1.0 - alpha)),
        }
    return output

