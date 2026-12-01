# Evaluation methodology

This note documents the assumptions behind the toolkit. The implementation is
small on purpose: every reported value should be traceable to an explicit score
convention, class definition, and threshold-selection rule.

## 1. Define the positive class

The positive class is configurable. In synthetic-speech detection it is often
`spoof`, but some challenge submissions use a score where larger values mean
`bonafide`. The CLI therefore requires both a positive label and a score
direction. It internally orients the scores so that larger values always mean
the positive class.

This avoids a common silent failure: calculating a valid-looking AUC or EER
after accidentally reversing the score semantics.

## 2. Separate threshold selection from final evaluation

EER is threshold-independent as a summary of the ROC operating point. F1,
precision, recall, and accuracy are not. If no threshold is supplied, this
toolkit uses the EER threshold for exploration. A final test report should use a
threshold selected on a disjoint development set:

```bash
speech-auth-eval evaluate test_scores.csv \
  --positive-label spoof \
  --threshold 0.413
```

Do not tune a threshold on the same test set used for the final claim.

## 3. Report more than one aggregate metric

Recommended minimum reporting:

- EER for comparability with anti-spoofing literature
- ROC-AUC for ranking quality
- F1 or balanced accuracy at a development-selected threshold
- class counts and the exact score convention

Accuracy alone can be misleading on imbalanced datasets.

## 4. Slice by deployment condition

Aggregate performance can hide failures specific to a codec, channel, attack
family, language, or recording environment. Add those fields to the score CSV
and repeat `--group-by`:

```bash
speech-auth-eval evaluate scores.csv \
  --group-by channel \
  --group-by attack_family
```

A slice containing only one class is explicitly skipped because ROC-AUC and EER
are undefined there.

## 5. Use uncertainty carefully

The bootstrap implementation resamples positive and negative examples
separately, preserving class counts. Its percentile intervals quantify sampling
uncertainty for the evaluated set. They do not account for dataset shift,
speaker dependence, repeated utterances, or training randomness.

For repeated speakers or sessions, replace per-file resampling with grouped
resampling at the speaker or session level.

## 6. Interpret the channel simulator correctly

The channel tool resamples audio, applies a speech-band filter, and optionally
performs quantized mu-law companding. It is useful for deterministic stress
tests. It is not a bit-exact G.711 packet implementation and does not simulate
packet loss, jitter, echo cancellation, or a full telephony network.

