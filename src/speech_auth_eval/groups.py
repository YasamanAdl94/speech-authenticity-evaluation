"""Slice-level evaluation for channels, codecs, sources, and other metadata."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .metrics import evaluate_scores


def evaluate_groups(
    frame: pd.DataFrame,
    labels: np.ndarray,
    scores: np.ndarray,
    group_columns: Sequence[str],
    *,
    threshold: float | None = None,
) -> list[dict[str, object]]:
    """Evaluate every value of each requested metadata column."""

    output: list[dict[str, object]] = []
    for column in group_columns:
        if column not in frame.columns:
            raise ValueError(f"group column {column!r} does not exist")
        for value, index in frame.groupby(column, dropna=False, sort=True).groups.items():
            positions = frame.index.get_indexer(index)
            group_labels = labels[positions]
            group_scores = scores[positions]
            row: dict[str, object] = {
                "group_column": column,
                "group_value": None if pd.isna(value) else str(value),
                "samples": int(positions.size),
            }
            if np.unique(group_labels).size != 2:
                row.update(
                    {
                        "status": "skipped",
                        "reason": "slice contains only one class",
                    }
                )
            else:
                row.update({"status": "ok", **evaluate_scores(
                    group_labels, group_scores, threshold=threshold
                ).to_dict()})
            output.append(row)
    return output

