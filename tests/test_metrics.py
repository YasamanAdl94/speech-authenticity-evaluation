import numpy as np
import pytest

from speech_auth_eval.metrics import equal_error_rate, evaluate_scores


def test_perfect_separation() -> None:
    labels = [0, 0, 0, 1, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    result = evaluate_scores(labels, scores)

    assert result.roc_auc == pytest.approx(1.0)
    assert result.eer == pytest.approx(0.0)
    assert result.f1 == pytest.approx(1.0)
    assert 0.3 < result.decision_threshold <= 0.7


def test_eer_with_overlap_is_finite() -> None:
    labels = [0, 0, 0, 1, 1, 1]
    scores = [0.1, 0.4, 0.7, 0.3, 0.6, 0.8]
    eer, threshold = equal_error_rate(labels, scores)

    assert 0.0 <= eer <= 1.0
    assert np.isfinite(threshold)


def test_fixed_threshold_is_respected() -> None:
    result = evaluate_scores([0, 0, 1, 1], [0.2, 0.6, 0.7, 0.9], threshold=0.65)
    assert result.decision_threshold == pytest.approx(0.65)
    assert result.accuracy == pytest.approx(1.0)


def test_rejects_single_class() -> None:
    with pytest.raises(ValueError, match="each class"):
        evaluate_scores([1, 1], [0.2, 0.8])


def test_rejects_nonfinite_scores() -> None:
    with pytest.raises(ValueError, match="finite"):
        evaluate_scores([0, 1], [0.1, np.nan])

