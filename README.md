# Speech Authenticity Evaluation

[![CI](https://github.com/YasamanAdl94/speech-authenticity-evaluation/actions/workflows/ci.yml/badge.svg)](https://github.com/YasamanAdl94/speech-authenticity-evaluation/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f.svg)](LICENSE)

A small, reproducible toolkit for evaluating synthetic-speech and voice
anti-spoofing systems. It makes score semantics, threshold selection,
slice-level failures, and telephony channel stress tests explicit.

The toolkit evaluates detector outputs; it does **not** ship a pretrained
detector or claim that a score alone establishes whether a recording is
authentic.

## What it covers

- EER, ROC-AUC, F1, precision, recall, accuracy, and balanced accuracy
- Explicit positive-class and score-direction controls
- Fixed-threshold evaluation or exploratory EER-threshold selection
- Slice analysis by codec, channel, attack family, language, or other metadata
- Deterministic, class-stratified bootstrap confidence intervals
- Telephony-style resampling, speech-band filtering, and mu-law stress testing
- A tested Python API and command-line interface

```mermaid
flowchart LR
    A[Score CSV] --> B[Validate labels and score direction]
    B --> C[Overall metrics]
    B --> D[Metadata slices]
    B --> E[Bootstrap intervals]
    F[Audio file] --> G[Telephony stress test]
```

## Quick start

```bash
git clone https://github.com/YasamanAdl94/speech-authenticity-evaluation.git
cd speech-authenticity-evaluation
python -m pip install -e .

speech-auth-eval evaluate examples/demo_scores.csv \
  --positive-label spoof \
  --group-by channel \
  --group-by attack_type
```

Output from the included synthetic demonstration scores:

```text
Speech-authenticity evaluation
----------------------------------
Samples              36
Positive / negative  18 / 18
Roc Auc              0.9414
Eer                  0.1667
F1                   0.8333
Balanced Accuracy    0.8333
Precision            0.8333
Recall               0.8333
Decision Threshold   0.52
Slices evaluated     6
```

These values demonstrate the interface; they are not results from a trained
model or a public benchmark.

## Input format

The minimum CSV contains one label and one score per file:

```csv
file_id,label,score,channel,attack_type
sample_001,bonafide,0.18,clean,bonafide
sample_002,spoof,0.87,clean,tts
```

By default, the positive label is `spoof` and larger scores mean more likely
positive. Both assumptions are configurable. For a system where larger scores
mean more likely bonafide:

```bash
speech-auth-eval evaluate scores.csv \
  --positive-label spoof \
  --score-direction higher-is-negative
```

This orientation step is recorded in the JSON report so that a plausible metric
cannot silently hide reversed score semantics.

## Thresholds and reports

Without `--threshold`, threshold-dependent metrics use the EER operating point.
For a final test report, select a threshold on a separate development set and
pass it explicitly:

```bash
speech-auth-eval evaluate test_scores.csv \
  --positive-label spoof \
  --threshold 0.413 \
  --group-by channel \
  --bootstrap 1000 \
  --seed 42 \
  --output reports/test_report.json
```

See [the methodology note](docs/methodology.md) for threshold leakage,
single-class slices, bootstrap interpretation, and reporting recommendations.

## Python API

```python
from speech_auth_eval import evaluate_scores

labels = [0, 0, 1, 1]
scores = [0.12, 0.31, 0.73, 0.91]

result = evaluate_scores(labels, scores, threshold=0.50)
print(result.to_dict())
```

The API expects scores already oriented so that larger values indicate the
positive class. The CSV loader and CLI can perform that orientation for you.

## Telephony-style stress test

```bash
speech-auth-eval channel-sim input.wav output_8khz_mulaw.wav
```

The pipeline converts stereo to mono, resamples to 8 kHz, applies a 300–3400 Hz
speech-band filter, and performs a quantized mu-law round trip. Use
`--no-mulaw` to test resampling and filtering alone.

This is a deterministic stress-test approximation—not a bit-exact G.711 packet
codec or a simulation of packet loss, jitter, or echo cancellation.

## Repository structure

```text
src/speech_auth_eval/  Metrics, slicing, bootstrap, channel simulation, CLI
tests/                 Unit and integration tests
examples/              Synthetic example score table
docs/                  Evaluation assumptions and reporting guidance
.github/workflows/     Python 3.10–3.12 continuous integration
```

## Development

```bash
python -m pip install -e ".[dev]"
ruff check .
pytest --cov=speech_auth_eval
```

## Scope and provenance

This is an independent public implementation built for transparent evaluation.
It contains no employer code, confidential architecture, proprietary data,
licensed research datasets, model weights, or unpublished thesis methods.

Active research and production repositories remain private while they contain
unpublished work, licensed datasets, or confidential industry code. Public
papers and selected research are available through the links below.

## Maintainer

**Yasmin Ahmadiadli** — Applied AI researcher and machine learning engineer
working across speech, audio, multimodal learning, signal processing, and
trustworthy AI.

[Academic website](https://yasamanadl94.github.io/) ·
[Google Scholar](https://scholar.google.com/citations?user=V6eIVVYAAAAJ&hl=en) ·
[LinkedIn](https://www.linkedin.com/in/yahmadiadli/) ·
[ORCID](https://orcid.org/0000-0003-0740-9557)

## License

[MIT](LICENSE)

