"""Input validation and score orientation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_score_table(
    path: str | Path,
    *,
    label_column: str = "label",
    score_column: str = "score",
    positive_label: str = "spoof",
    higher_is_positive: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Load a CSV and return the frame, binary labels, and oriented scores."""

    frame = pd.read_csv(path)
    missing = {label_column, score_column} - set(frame.columns)
    if missing:
        raise ValueError(f"missing required column(s): {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError("score table is empty")
    if frame[[label_column, score_column]].isna().any().any():
        raise ValueError("label and score columns cannot contain missing values")

    unique_labels = frame[label_column].astype(str).unique()
    if unique_labels.size != 2:
        raise ValueError(
            f"expected exactly two labels, found {unique_labels.size}: "
            f"{', '.join(map(str, unique_labels))}"
        )
    if str(positive_label) not in set(map(str, unique_labels)):
        raise ValueError(f"positive label {positive_label!r} is not present in the data")

    labels = (frame[label_column].astype(str) == str(positive_label)).to_numpy(dtype=np.int8)
    scores = pd.to_numeric(frame[score_column], errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must contain only finite values")
    if not higher_is_positive:
        scores = -scores
    return frame, labels, scores

