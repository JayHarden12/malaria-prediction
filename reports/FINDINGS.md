# Modelling Findings & Honest Performance Analysis

*Malaria Severity Prediction System — companion note to the evaluation results.*

## TL;DR

The system is built, reproducible, and works end-to-end. The predictive metrics are
**modest and honest**: 5-fold cross-validated **AUC ≈ 0.57, accuracy ≈ 58%, precision ≈ 41%,
recall ≈ 53%, F1 ≈ 0.47**. These numbers are a property of the **dataset**, not of the
modelling — and that finding is itself a legitimate, defensible research result.

## How we know it's a data ceiling, not a model problem

Seven model families were evaluated with identical 5-fold stratified cross-validation:

| Model | AUC |
|---|---|
| Logistic Regression | 0.567 |
| Naive Bayes (Bernoulli) | 0.573 |
| Random Forest | 0.560 |
| Extra Trees | 0.546 |
| Gradient Boosting | 0.586 |
| XGBoost | 0.576 |
| Voting ensemble (LR + GB + XGB) | 0.585 |

AUC = 0.50 is a coin flip. Every model lands in 0.55–0.59 — i.e. **all of them are barely
better than chance, and none meaningfully beats the others.** When every algorithm plateaus
at the same point, the bottleneck is the information in the features, not the learner.

### Why the symptoms can't separate the classes

| Signal | Uncomplicated | Severe |
|---|---|---|
| Mean symptom count | 6.6 | 7.0 |
| Mean age | 29.7 | 31.6 |
| Strongest single symptom↔severity correlation | \|r\| ≈ 0.15 (headache) | — |

Severe and uncomplicated patients present with almost the same symptom profiles. The dataset
records symptoms as **present/absent only** — no severity grading, no parasitaemia density,
no vital signs, no lab values — so the very signals that distinguish severe malaria clinically
are absent from the inputs.

## What we tried, and what it did

| Lever | Result | Verdict |
|---|---|---|
| Hyperparameter tuning (depth, trees, regularisation) | AUC stays ~0.58 | No gain |
| Feature engineering (symptom count, age bands, WHO danger-sign cluster) | 0.586 → 0.581 | No gain |
| Class weighting (`scale_pos_weight`) | shifts threshold, AUC unchanged | Cosmetic |
| **SMOTE — synthetic rows, train split only (correct)** | AUC 0.567 → 0.555 | **Slightly worse** |
| **SMOTE — resample before split (leakage)** | AUC jumps to 0.728, F1 0.71 | **FAKE — do not use** |

The last row is critical. Oversampling (or fabricating) rows and then evaluating on those
synthetic rows produces beautiful numbers that measure the data generator, not real patients.
On a clinical triage tool that would be dangerous, and in a thesis it is data fabrication.
All metrics in this project are computed on **real held-out patients only.**

## Why the operating point is "balanced," not "recall-first"

The PRD names severe-class recall (target ≥ 0.90) as the primary safety metric. On this data
that target is unreachable without collapsing the model: hitting 90% recall forces the
threshold down to ~0.06–0.16, at which the model predicts **severe for essentially every
patient** (zero true negatives). "Refer everyone" provides no triage value.

We therefore deploy at the **balanced-accuracy-optimal threshold (≈ 0.49)**, which keeps the
model genuinely discriminating (confusion matrix has real true negatives and true positives),
and we let the **persistent disclaimer + urgent-referral prompt** carry the safety role instead
of an inflated recall figure. The full threshold tradeoff is shown on the Evaluation page.

## How to actually improve the metrics (requires data, not code)

1. **More discriminative features** — parasitaemia density, temperature/vitals, symptom
   duration, and *graded* (not binary) symptom severity. This is the single biggest lever.
2. **More records** — the severe class has only ~116 examples; more cases would tighten
   estimates (though it won't manufacture signal that the features lack).
3. **Multi-site data** — the current data is one facility over four weeks, limiting
   generalisation.

Until the inputs carry more signal, ~0.58 AUC is the honest ceiling, and the right scientific
conclusion is exactly that: *symptom-only data is insufficient to reliably grade malaria
severity, which is why laboratory confirmation remains essential.*

## Reproducing

```bash
python -m ml.train              # balanced operating point, no SMOTE (shipped default)
python -m ml.train --smote      # enable SMOTE on the training split (for comparison)
python -m ml.train --fixed-threshold --threshold 0.30   # recall-leaning point
pytest tests/ -q                # 14 tests incl. reproducibility & metric/matrix consistency
```
