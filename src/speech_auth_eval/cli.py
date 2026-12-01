"""Command-line interface."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from .bootstrap import bootstrap_intervals
from .channel import simulate_file
from .data import load_score_table
from .groups import evaluate_groups
from .metrics import evaluate_scores


def _metric_line(name: str, value: float) -> str:
    label = name.replace("_", " ").title()
    if name in {"eer", "roc_auc", "accuracy", "balanced_accuracy", "precision", "recall", "f1"}:
        return f"{label:<20} {value:.4f}"
    return f"{label:<20} {value:.6g}"


def _write_json(payload: dict[str, object], path: str | None) -> None:
    rendered = json.dumps(payload, indent=2, sort_keys=True)
    if path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


def _run_evaluate(args: argparse.Namespace) -> int:
    higher_is_positive = args.score_direction == "higher-is-positive"
    frame, labels, scores = load_score_table(
        args.input,
        label_column=args.label_column,
        score_column=args.score_column,
        positive_label=args.positive_label,
        higher_is_positive=higher_is_positive,
    )
    result = evaluate_scores(labels, scores, threshold=args.threshold)
    payload: dict[str, object] = {
        "input": str(args.input),
        "label_column": args.label_column,
        "score_column": args.score_column,
        "positive_label": args.positive_label,
        "score_direction": args.score_direction,
        "overall": result.to_dict(),
    }
    if args.group_by:
        payload["groups"] = evaluate_groups(
            frame,
            labels,
            scores,
            args.group_by,
            threshold=result.decision_threshold,
        )
    if args.bootstrap:
        payload["bootstrap"] = {
            "resamples": args.bootstrap,
            "confidence": args.confidence,
            "seed": args.seed,
            "intervals": bootstrap_intervals(
                labels,
                scores,
                resamples=args.bootstrap,
                confidence=args.confidence,
                seed=args.seed,
                threshold=result.decision_threshold,
            ),
        }

    if args.json or args.output:
        _write_json(payload, args.output)
    else:
        print("Speech-authenticity evaluation")
        print("-" * 34)
        print(f"Samples              {result.samples}")
        print(f"Positive / negative  {result.positives} / {result.negatives}")
        for name in ("roc_auc", "eer", "f1", "balanced_accuracy", "precision", "recall"):
            print(_metric_line(name, float(getattr(result, name))))
        print(_metric_line("decision_threshold", result.decision_threshold))
        if args.group_by:
            print(f"Slices evaluated     {len(payload['groups'])}")
    return 0


def _run_channel(args: argparse.Namespace) -> int:
    payload = simulate_file(
        args.input,
        args.output,
        target_rate=args.sample_rate,
        apply_mulaw=not args.no_mulaw,
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="speech-auth-eval",
        description="Evaluate synthetic-speech detector scores and test channel robustness.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a CSV of labels and scores")
    evaluate.add_argument("input", help="CSV containing labels and detector scores")
    evaluate.add_argument("--label-column", default="label")
    evaluate.add_argument("--score-column", default="score")
    evaluate.add_argument("--positive-label", default="spoof")
    evaluate.add_argument(
        "--score-direction",
        choices=("higher-is-positive", "higher-is-negative"),
        default="higher-is-positive",
    )
    evaluate.add_argument(
        "--threshold",
        type=float,
        help="fixed oriented-score threshold; defaults to the EER point",
    )
    evaluate.add_argument(
        "--group-by",
        action="append",
        default=[],
        help="metadata column to evaluate separately; repeat for multiple columns",
    )
    evaluate.add_argument("--bootstrap", type=int, default=0, help="stratified resamples")
    evaluate.add_argument("--confidence", type=float, default=0.95)
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument("--output", help="write the full JSON report to this path")
    evaluate.add_argument("--json", action="store_true", help="print JSON instead of a table")
    evaluate.set_defaults(func=_run_evaluate)

    channel = subparsers.add_parser("channel-sim", help="create a telephony-stressed WAV")
    channel.add_argument("input")
    channel.add_argument("output")
    channel.add_argument("--sample-rate", type=int, default=8000)
    channel.add_argument("--no-mulaw", action="store_true")
    channel.set_defaults(func=_run_channel)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 2

