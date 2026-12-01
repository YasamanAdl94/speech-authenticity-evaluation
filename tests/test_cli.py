import json
from pathlib import Path

import pandas as pd

from speech_auth_eval.cli import main


def test_evaluate_cli_writes_report(tmp_path: Path) -> None:
    scores = tmp_path / "scores.csv"
    report = tmp_path / "report.json"
    pd.DataFrame(
        {
            "label": ["real", "real", "spoof", "spoof"],
            "score": [0.1, 0.2, 0.8, 0.9],
            "channel": ["clean", "tel", "clean", "tel"],
        }
    ).to_csv(scores, index=False)

    exit_code = main(
        [
            "evaluate",
            str(scores),
            "--positive-label",
            "spoof",
            "--group-by",
            "channel",
            "--bootstrap",
            "10",
            "--output",
            str(report),
        ]
    )

    assert exit_code == 0
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["overall"]["roc_auc"] == 1.0
    assert len(payload["groups"]) == 2
    assert payload["bootstrap"]["resamples"] == 10

