# ADR-001: Statistical two-sample tests with FDR correction over ML-based drift classifiers

Status: accepted
Date: 2026-07-31

## Context

drift-radar must decide, continuously and per feature, whether production
traffic still looks like the training distribution. Two broad families of
approaches exist:

1. Classical two-sample tests per feature (Kolmogorov-Smirnov for numeric,
   chi-squared for categorical), with a magnitude measure (PSI) alongside.
2. Learned drift detectors: train a domain classifier to separate reference
   from live data, alarm when its AUC exceeds a threshold, or use learned
   embeddings and distance measures.

The service runs as a sidecar next to scoring services owned by other teams.
Whatever it raises must be explainable to an on-call engineer at 3 am, and
its false alarm behaviour must be tunable as a budget.

A separate problem compounds the choice: with F monitored features, testing
each at alpha = 0.05 gives a family-wise false alarm rate near
1 - 0.95^F. At 9 streams that is roughly 37 percent per evaluation round,
measured at 36 percent in benchmark/results/detection_quality.json.

## Options

1. Per-feature classical tests, naive thresholding at alpha.
2. Per-feature classical tests, alert budget spent through Benjamini-Hochberg
   (FDR) or Bonferroni (FWER) across the feature set per evaluation round.
3. Domain classifier drift detection (train a model to distinguish reference
   from live window).
4. Adopt a drift library (evidently, alibi-detect) wholesale.

## Decision

Option 2. scipy provides ks_2samp and chi2_contingency; everything around
them is built here: windowing, category alignment, PSI, the correction layer
(driftradar/correction.py), and the alert state machine. Benjamini-Hochberg
is the default because with many features FDR control keeps power while
holding the share of false discoveries at alpha; Bonferroni remains available
via DRIFTRADAR_CORRECTION for teams that want strict FWER control.

Reasons:

- Interpretability: an alarm carries the feature name, the test statistic,
  the p-value and the PSI. There is no model to second-guess.
- No training data needed beyond the reference snapshot: a domain classifier
  needs training, tuning and monitoring of its own, a monitor watching the
  monitor.
- Controlled false alarms: the correction turns "p < 0.05 somewhere" into an
  explicit alert budget. Measured: per-evaluation false-positive rate on
  drift-free streams fell from 0.359 naive to 0.041 with BH at alpha 0.05
  (30 runs x 60 evaluation rounds, benchmark/results/detection_quality.json).
- Cost: tests on a 2000-row window run in milliseconds on 2 vCPU, no GPU,
  no model artifacts.

## Consequences

- Univariate only: correlated drift that preserves marginals is invisible
  (accepted, see "Intentionally out of scope" in the README, with the trigger
  to revisit).
- Two knobs (alpha, correction) instead of a learned threshold, which is a
  feature for operators but means detection power depends on window sizing.
- KS is insensitive in extreme tails; PSI bands partially compensate.
- Sliding windows make consecutive evaluations dependent, which the state
  machine must handle explicitly (see the confirmation mechanism in
  driftradar/state.py, added after measurement, commit cf57d72).
