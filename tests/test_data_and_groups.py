from pathlib import Path

import pandas as pd
import pytest

from speech_auth_eval.data import load_score_table
from speech_auth_eval.groups import evaluate_groups


def test_score_orientation(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    pd.DataFrame(
        {
            "label": ["real", "real", "spoof", "spoof"],
            "score": [0.9, 0.8, 0.2, 0.1],
            "channel": ["a", "b", "a", "b"],
        }
    ).to_csv(path, index=False)

    frame, labels, scores = load_score_table(
        path, positive_label="spoof", higher_is_positive=False
    )
    assert labels.tolist() == [0, 0, 1, 1]
    assert scores.tolist() == [-0.9, -0.8, -0.2, -0.1]

    rows = evaluate_groups(frame, labels, scores, ["channel"])
    assert len(rows) == 2
    assert all(row["status"] == "ok" for row in rows)


def test_missing_group_column(tmp_path: Path) -> None:
    path = tmp_path / "scores.csv"
    pd.DataFrame({"label": ["real", "spoof"], "score": [0.1, 0.9]}).to_csv(
        path, index=False
    )
    frame, labels, scores = load_score_table(path, positive_label="spoof")
    with pytest.raises(ValueError, match="does not exist"):
        evaluate_groups(frame, labels, scores, ["codec"])

