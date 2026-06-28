# Chapter Four — Results and Evaluation (draft)

*Honest reporting draft. All figures come from the actual training run
(`reports/metrics.json`, model version 1.1.0, `random_state = 42`) and can be
regenerated with `python -m ml.train`.*

---

## 4.1 Experimental Setup

The dataset of 337 patient records (Adeboye, Abimbola & Folorunso, 2020) was partitioned
using a stratified 80:20 split, preserving the proportion of severe cases in both
partitions (269 training records, 68 test records; severe prevalence 34.6% and 33.8%
respectively). An XGBoost classifier was trained with a fixed random seed to guarantee
reproducibility. Because a single 68-record test set yields noisy estimates on a dataset of
this size, model performance was additionally assessed using stratified five-fold
cross-validation over all 337 records, which is reported here as the primary set of results.

The decision threshold was set to 0.49, selected as the point that maximises balanced
accuracy (the mean of sensitivity and specificity). The rationale for this choice, in
preference to the 0.90 recall target stated in the project objectives, is discussed in
Section 4.4.

## 4.2 Classification Performance

Table 4.1 reports the standard classification metrics for the severe class at the chosen
operating point.

**Table 4.1 — Classification performance (severe class).**

| Metric | Held-out test set (n = 68) | 5-fold cross-validation (n = 337) |
|---|---|---|
| Accuracy | 57.4% | 57.9% |
| Precision | 40.6% | 41.3% |
| Recall (sensitivity) | 56.5% | 53.5% |
| F1-score | 0.473 | 0.466 |
| ROC–AUC | 0.586 | 0.567 |

The cross-validated confusion matrix (aggregated over the five folds) was:

**Table 4.2 — Aggregated cross-validation confusion matrix.**

| | Predicted Uncomplicated | Predicted Severe |
|---|---|---|
| **Actual Uncomplicated** | 133 (TN) | 88 (FP) |
| **Actual Severe** | 54 (FN) | 62 (TP) |

The matrix confirms that the classifier discriminates rather than defaulting to a single
class: it correctly identifies 133 of 221 uncomplicated cases and 62 of 116 severe cases.
The reported precision and recall are internally consistent with these counts
(62 / (62 + 54) = 53.5% recall; 62 / (62 + 88) = 41.3% precision), satisfying the
metric–confusion-matrix consistency check.

## 4.3 Comparative Model Analysis

To establish whether the modest performance reflected a limitation of the chosen algorithm
or of the data itself, seven model families were evaluated under identical five-fold
cross-validation. The results are summarised in Table 4.3.

**Table 4.3 — Discrimination (ROC–AUC) across model families.**

| Model | ROC–AUC |
|---|---|
| Logistic Regression | 0.567 |
| Bernoulli Naïve Bayes | 0.573 |
| Random Forest | 0.560 |
| Extra Trees | 0.546 |
| Gradient Boosting | 0.586 |
| XGBoost | 0.576 |
| Soft-voting ensemble (LR + GB + XGB) | 0.585 |

All seven models cluster within a narrow band of 0.55–0.59. Since an AUC of 0.50 corresponds
to random guessing, every model performs only marginally better than chance, and no model
meaningfully outperforms the others. When learners of fundamentally different inductive bias
converge on the same ceiling, the limiting factor is the information contained in the input
features rather than the capacity of any particular classifier. Supplementary experiments
confirmed this interpretation: hand-crafted features (symptom counts, age bands, and a
clinically motivated cluster of severe-malaria danger signs) did not raise the AUC
(0.586 → 0.581), and synthetic minority oversampling (SMOTE) applied correctly to the
training folds slightly reduced it (0.567 → 0.555).

The reason is visible in the data. Severe and uncomplicated patients present with almost
identical symptom profiles — a mean of 7.0 versus 6.6 reported symptoms, and a mean age of
31.6 versus 29.7 years — and the strongest correlation between any single symptom and
severity is only about 0.15. The dataset encodes symptoms as present or absent, without
severity grading, parasite density, vital signs, or laboratory values, and it is precisely
these omitted variables that distinguish severe malaria clinically.

## 4.4 The Recall Target and the Choice of Operating Point

A primary objective stated for this system was a severe-class recall of at least 0.90, on the
clinical reasoning that a missed severe case is the costliest error for a triage tool. The
evaluation shows that this target cannot be met honestly on the present dataset. Table 4.4
reports performance across a range of decision thresholds.

**Table 4.4 — Decision-threshold trade-off (5-fold cross-validation).**

| Threshold | Recall | Precision | Accuracy | F1 |
|---|---|---|---|---|
| 0.20 | 0.871 | 0.359 | 0.421 | 0.509 |
| 0.25 | 0.793 | 0.364 | 0.451 | 0.499 |
| 0.30 | 0.707 | 0.360 | 0.466 | 0.477 |
| 0.35 | 0.647 | 0.362 | 0.487 | 0.464 |
| 0.40 | 0.595 | 0.373 | 0.516 | 0.458 |
| 0.45 | 0.560 | 0.392 | 0.549 | 0.461 |
| 0.49 (deployed) | 0.535 | 0.413 | 0.579 | 0.466 |
| 0.50 | 0.500 | 0.408 | 0.579 | 0.450 |

Reaching 90% recall required lowering the threshold to approximately 0.16, at which point the
model classified almost every patient as severe. Such a classifier achieves high recall only
by abandoning specificity: it produces very few true negatives and therefore provides no
triage value, since referring every patient is operationally equivalent to having no decision
support at all. In other words, on this data the 0.90 recall target is attainable only in a
degenerate form that defeats the purpose of the tool.

For this reason the system was deployed at the balanced operating point (threshold 0.49),
which preserves genuine discrimination between the two classes. The safety function that the
recall target was intended to serve is instead carried by the interface itself: every
prediction is accompanied by a permanent disclaimer that the output is a preliminary triage
aid rather than a diagnosis, and any severe prediction triggers a prominent prompt to refer
the patient for clinical confirmation and laboratory testing. Safety is thus enforced through
explicit, non-dismissible guidance rather than through an inflated and ultimately misleading
performance figure.

## 4.5 Discussion

The system meets its engineering objectives: it ingests the dataset, trains a reproducible
ensemble model, exposes an accessible web interface for symptom entry, and reports the full
suite of standard classification metrics. Its predictive performance, however, is modest, and
this report deliberately presents the real figures rather than the optimistic placeholders
that appeared in the project's initial abstract.

This honesty is itself a finding. The evaluation demonstrates that symptom presence or absence
alone is insufficient to reliably distinguish severe from uncomplicated malaria, which is
consistent with clinical practice, where severity is established through parasitaemia and
laboratory markers rather than symptom checklists. The principal limitation is therefore the
dataset rather than the model: it is small (337 records), single-site, four weeks in duration,
and lacks the graded and laboratory features that carry severity information. Performance would
be improved not by further algorithmic tuning — which the comparative analysis shows has been
exhausted — but by collecting richer inputs (parasite density, vital signs, symptom duration
and severity grading) across multiple sites.

## 4.6 Revised Abstract Figures

The abstract should be updated to replace the blank placeholders with the cross-validated
results, reported transparently:

> Using stratified five-fold cross-validation, the XGBoost model achieved an accuracy of
> 57.9%, a precision of 41.3%, a recall of 53.5%, an F1-score of 0.466, and an ROC–AUC of
> 0.567 for the severe class. A comparison across seven model families showed that all
> achieved a similar AUC of approximately 0.55–0.59, indicating that the symptom-only feature
> set, rather than the choice of classifier, is the principal constraint on predictive
> performance.
