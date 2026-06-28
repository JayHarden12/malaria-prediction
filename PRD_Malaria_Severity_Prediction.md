# Product Requirements Document — Malaria Severity Prediction System

**Product:** Symptom-based machine-learning system that predicts malaria *severity* (severe vs. uncomplicated) as a triage aid
**Source document:** *Disease Prediction System Using Symptoms: A Use Case of Malaria* (Chapters 1–3 draft)
**Stack:** Python 3.11+ · XGBoost · Streamlit (multi-page)
**Document status:** Draft v1.0 · Owner: Product Eng · Last updated: 2026-06-24

> **Safety framing (governs the entire document).** This system is a **preliminary triage aid, not a diagnostic device**. It must never present itself as a substitute for clinical diagnosis, laboratory testing (microscopy/RDT), or professional medical judgement. `[Src §1 Scope: "the system will only provide preliminary predictions and not replace professional medical diagnosis"]` Every prediction surface must carry an explicit disclaimer and a referral prompt (FR-004).

---

## Traceability conventions

| Tag | Meaning |
|---|---|
| `[Src §X]` | Traces directly to a section of the source thesis (Chapters 1–3). |
| `[Assumption]` | Source is silent; an explicit decision is made here and listed in §15.2. |
| `[Industry standard]` | Standard ML/product practice added for completeness. |

---

## 1. Executive Summary

### 1.1 Problem
Malaria carries one of the heaviest disease burdens in sub-Saharan Africa, and Nigeria sits near its centre `[Src §1.1]`. Conventional diagnosis (microscopy, RDTs) needs trained staff and equipment that are scarce in rural settings where transmission is highest `[Src §1.2]`. Two gaps limit existing ML work: few studies apply ensemble methods like XGBoost to *symptom-based* malaria prediction, and most prototypes live in Jupyter/Colab — beyond the reach of non-technical health workers and patients `[Src §1.2]`.

### 1.2 Target users
Frontline/community health workers performing preliminary screening, and individuals in remote areas self-assessing symptoms before seeking care `[Src §1.5]`. Secondary: researchers in health informatics/AI `[Src §1.5]`.

### 1.3 Goals (mapped to thesis objectives)
1. Collect and pre-process a relevant malaria symptom/severity dataset `[Src §1 Obj 1]`.
2. Identify and select the symptom features most relevant to severity `[Src §1 Obj 2]`.
3. Provide a user-friendly interface to input symptoms and receive a prediction `[Src §1 Obj 3]`.
4. Train and implement an ensemble model (XGBoost) that predicts severity `[Src §1 Obj 4]`.
5. Evaluate the system using standard classification metrics `[Src §1 Obj 5]`.

### 1.4 Non-goals
- Diagnosis or prediction of **any disease other than malaria** `[Src §1 Scope]`.
- Distinguishing malaria *presence/absence* — the task is **severity** (severe vs. uncomplicated) given malaria `[Src §1 Aim, §3.4]`.
- Replacing clinical diagnosis or lab confirmation `[Src §1 Scope]`.
- Native mobile apps; the product is web-based `[Src §1 Scope]`.
- Collecting or storing patient-identifying data `[Src §3 Ethics]`.

### 1.5 North Star
> **A health worker in a low-resource setting can enter a patient's symptoms and, in seconds, get a trustworthy severe-vs-uncomplicated flag that catches severe cases for urgent referral — without missing the ones that matter.**

The single most important quality is **recall on the severe class**: a missed severe case is the most costly error for a triage tool `[Src §3 Recall]`.

### 1.6 Top success metrics

| # | Metric | Definition | Target |
|---|---|---|---|
| M1 | **Severe-class recall** | TP / (TP+FN) on the severe class, held-out test set | ≥ 0.90 (primary safety metric) `[Assumption — thesis leaves figures blank]` |
| M2 | Overall accuracy | (TP+TN)/total | ≥ 0.85 `[Assumption]` |
| M3 | F1 (severe class) | harmonic mean of precision/recall | ≥ 0.85 `[Assumption]` |
| M4 | Prediction latency | input submit → result render | < 1.0 s p95 `[Industry standard]` |
| M5 | Disclaimer presence | prediction screens showing the medical disclaimer | 100%, always `[Src §1 Scope]` |
| M6 | Reproducibility | identical metrics on re-run with fixed seed | exact match `[Src §3 pseudocode: "Fix random_state"]` |

> Targets are placeholders pending the actual training run; the thesis abstract still reads *"accuracy __%, precision __%, recall __%, F1 __%"* (gap G-1, §15.2).

---

## 2. Scope & Out-of-Scope

### 2.1 In scope
- Symptom + demographic input: age, gender, and the **15 dataset symptoms** `[Src §3.4]` (FR-001).
- XGBoost inference returning severe vs. uncomplicated `[Src §3 Aim, §3.5]` (FR-002).
- Confidence cue (predicted probability) `[Src §1 Abstract: "immediate prediction with a confidence cue"]` (FR-003).
- Medical disclaimer + referral guidance on every result `[Src §1 Scope]` (FR-004).
- Offline training pipeline: load → preprocess → stratified 80:20 split → train → serialize (Pickle) `[Src §3.4, §3 pseudocode]` (FR-007).
- Evaluation reporting: accuracy, precision, recall, F1, confusion matrix `[Src §3 Metrics]` (FR-008).
- Multi-page Streamlit app loading the serialized model `[Src §1 Abstract]` (FR-009).
- About/model-card page with dataset provenance and ethics `[Src §3.4, §3 Ethics]` (FR-011).

### 2.2 Out of scope (explicit exclusions)
- Other diseases / general diagnosis `[Src §1 Scope]`.
- Live integration with hospital systems / EHR `[Assumption]`.
- Image-based malaria detection (blood smears) — this is a symptom-driven model `[Src §1.1]`.
- Treatment recommendation or dosage `[Assumption — safety]`.
- Storing identifiable patient data `[Src §3 Ethics]`.

---

## 3. Users & Use Cases

### 3.1 Personas

| Persona | Role | Capabilities | Constraints |
|---|---|---|---|
| Community/Frontline Health Worker | Primary | Enter patient symptoms, read severity flag + confidence, act on referral guidance | Non-technical; low-bandwidth devices `[Src §1.2]` |
| Patient / Individual (remote) | Primary | Self-enter symptoms, read result + "see a clinician" guidance | Health-literacy varies; needs plain language `[Src §1.5]` |
| Researcher / Evaluator | Secondary | Run training pipeline, view evaluation metrics & confusion matrix `[Src §1.5]` | Technical |
| Maintainer / ML Engineer | Operator | Retrain, re-serialize, version the model artifact | Trusted `[Assumption]` |

### 3.2 Use-case matrix (Persona × Goal × Frequency × MoSCoW)

| Goal | Persona | Frequency | Priority |
|---|---|---|---|
| Enter symptoms & get severity flag | Health worker / patient | Per patient | Must |
| See confidence cue | Health worker / patient | Per prediction | Must |
| See disclaimer + referral guidance | All | Per prediction | Must |
| Reset and run a new prediction | Health worker | Per patient | Must |
| View model info / dataset provenance | All | Rare | Should |
| Train & serialize model | Researcher/Engineer | Per release | Must |
| View evaluation metrics & confusion matrix | Researcher | Per release | Must |
| See contributing symptoms (explanation) | Health worker | Per prediction | Could |

### 3.3 Roles & permissions

| Capability | Patient | Health Worker | Researcher | Maintainer |
|---|---|---|---|---|
| Run inference (UI) | ✔ | ✔ | ✔ | ✔ |
| View model card | ✔ | ✔ | ✔ | ✔ |
| View evaluation dashboard | – `[Assumption]` | – | ✔ | ✔ |
| Run training pipeline | – | – | ✔ (offline) | ✔ |
| Replace model artifact | – | – | – | ✔ |

> The inference UI requires **no login** — it's an open triage aid collecting no identifiable data `[Src §3 Ethics]`. The training pipeline and artifact replacement are operator-only, offline tasks. `[Assumption]`

---

## 4. Functional Requirements (exhaustive)

### FR-001 — Symptom & Demographic Input
- **Description / why:** Collect the exact inputs the model was trained on. `[Src §3.4]`
- **Inputs (must match the dataset's feature schema exactly):** `age` (integer, plausibility-bounded); `gender` (0=male, 1=female, ordinal) `[Src §3.4]`; and the **15 binary symptoms**: fever, cold, rigor, fatigue, headache, bitter tongue, vomiting, diarrhoea, convulsion, anaemia, jaundice, coca-cola-coloured urine, hypoglycaemia, prostration, hyperpyrexia (each 0=absent, 1=present) `[Src §3.4]`.
- **Behavior:** Render symptoms as toggles/checkboxes (default 0); age as a numeric input; gender as a two-option control. Inputs are assembled in the **exact column order the model expects** (feature-order contract, §7.3). Empty state: all symptoms unchecked, age blank. Error states: out-of-range age, no symptoms selected (warn, allow), feature-order mismatch (hard fail at load — see FR-009).
- **Validation:** `age` ≥0 and ≤120 `[Assumption]`; symptoms strictly 0/1; gender ∈ {0,1}.
- **Acceptance criteria:**
  1. GIVEN the input page, WHEN it renders, THEN all 15 dataset symptoms plus age and gender appear, and no other symptoms.
  2. GIVEN an age of 200, WHEN entered, THEN it is rejected with a plausibility error.
  3. GIVEN a completed form, WHEN submitted, THEN inputs are passed to the model in the trained feature order.
- **Telemetry:** `prediction_input_submitted{n_symptoms_present, age_band, gender}` (no identifiers).
- **Open question:** Scope §1 lists illustrative symptoms (chills, sweating, nausea) **not in the dataset**; the UI must follow the dataset's 15, not the scope's examples (gap G-2).

### FR-002 — Severity Prediction (XGBoost Inference)
- **Description / why:** Produce a binary severity prediction (0=uncomplicated, 1=severe) from inputs. `[Src §1 Aim, §3.5]`
- **Behavior:** Load the serialized XGBoost model (FR-009), compute the predicted probability of the severe class, apply the decision threshold, and return the label. Default threshold 0.5 `[Src §3 pseudocode]`, but configurable to favour recall (G-5). Edge cases: model not loaded (block with error), all-zero symptom vector (still predict, but surface low-confidence note).
- **Outputs:** `{label: "severe"|"uncomplicated", probability_severe: float}`.
- **Acceptance criteria:**
  1. GIVEN a valid input vector, WHEN submitted, THEN a label and a severe-class probability are returned.
  2. GIVEN `probability_severe ≥ threshold`, WHEN classified, THEN label = "severe"; otherwise "uncomplicated".
  3. GIVEN the model artifact is missing/corrupt, WHEN inference is attempted, THEN the app shows a clear error and does not fabricate a result.
- **Telemetry:** `prediction_made{label, probability_bucket, threshold}`.

### FR-003 — Confidence Cue
- **Description / why:** Communicate model confidence so users weigh the result appropriately. `[Src §1 Abstract]`
- **Behavior:** Display the severe-class probability as a percentage and a qualitative band (e.g., low/medium/high) `[Assumption]`. Never present confidence as diagnostic certainty.
- **Acceptance criteria:**
  1. GIVEN a prediction, WHEN the result renders, THEN a numeric confidence and a qualitative band appear alongside the label.
  2. GIVEN a borderline probability near the threshold, WHEN shown, THEN the UI signals uncertainty and reinforces the referral prompt (FR-004).
  3. GIVEN any result, WHEN displayed, THEN confidence is framed as model probability, not clinical certainty.
- **Telemetry:** `confidence_shown{band}`.

### FR-004 — Clinical Disclaimer & Referral Guidance (safety-critical)
- **Description / why:** Prevent over-reliance; reinforce that this is triage support. `[Src §1 Scope]`
- **Behavior:** Every prediction screen displays a persistent, non-dismissable disclaimer ("This is a preliminary triage aid, not a medical diagnosis. Confirm with a clinician and laboratory testing.") and, for a **severe** result, a prominent **"seek urgent care / refer now"** prompt `[Assumption — safety]`. A first-run notice states the same before the first prediction.
- **Acceptance criteria:**
  1. GIVEN any prediction result, WHEN it renders, THEN the disclaimer is visible without scrolling on phone and desktop.
  2. GIVEN a "severe" prediction, WHEN it renders, THEN an urgent-referral message is shown prominently.
  3. GIVEN a first-time user, WHEN they open the app, THEN a one-time triage-aid notice is shown before any result.
- **Telemetry:** `disclaimer_rendered`, `severe_referral_shown`.

### FR-005 — Input Validation & Edge Cases
- **Description / why:** Guard against malformed or implausible inputs. `[Src §3.4 preprocessing]`
- **Behavior:** Reject non-numeric age; clamp/flag implausible ages; ensure exactly the expected feature set; handle "no symptoms selected" by warning while still allowing a (low-signal) prediction. Missing/inconsistent values are blocked before inference (mirrors training-time checks) `[Src §3 pseudocode Step 2]`.
- **Acceptance criteria:**
  1. GIVEN a blank age, WHEN submitting, THEN submission is blocked with guidance.
  2. GIVEN zero symptoms checked, WHEN submitting, THEN the app warns but allows, labelling the result low-signal.
  3. GIVEN an internally inconsistent input set, WHEN submitting, THEN it is rejected before inference.
- **Telemetry:** `input_validation_failed{reason}`.

### FR-006 — Result Explanation (contributing symptoms) — *Could*
- **Description / why:** Increase trust and clinical usefulness by showing which inputs drove the prediction. `[Industry standard]`
- **Behavior:** Display top contributing features (e.g., XGBoost feature importance or SHAP values) for the current prediction `[Assumption]`. Clearly labelled as model attribution, not clinical reasoning.
- **Acceptance criteria:**
  1. GIVEN a prediction, WHEN explanation is enabled, THEN the top contributing symptoms are listed.
  2. GIVEN explanation is shown, WHEN read, THEN it is framed as model attribution, not medical advice.
  3. GIVEN explanation computation fails, WHEN rendering, THEN the prediction still shows without the explanation.
- **Telemetry:** `explanation_shown{top_features}`.

### FR-007 — Model Training Pipeline (offline)
- **Description / why:** Produce the serialized model the app serves. `[Src §3.4, §3 pseudocode]`
- **Behavior (pipeline steps):**
  1. Load the Adeboye et al. (2020) dataset (337 records) `[Src §3.4]`.
  2. Check for missing/inconsistent values; confirm symptoms are binary; separate `X` (features) from `y` (severity) `[Src §3 pseudocode Step 2]`.
  3. Stratified 80:20 train/test split preserving the severe/uncomplicated ratio; fixed `random_state` `[Src §3 pseudocode Step 3]`.
  4. Train XGBoost with declared hyperparameters (`n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `min_child_weight`) `[Src §3.5]`.
  5. (Recommended) class-imbalance handling — `scale_pos_weight` or threshold tuning — given the recall priority and small/imbalanced data `[Assumption — gap G-3]`.
  6. Serialize the fitted model **plus the feature-order contract and metadata** with Pickle `[Src §3 pseudocode Step 9]`.
- **Outputs:** `model.pkl` (estimator + feature order + version + training date + metrics + threshold).
- **Acceptance criteria:**
  1. GIVEN the dataset, WHEN the pipeline runs, THEN it produces a serialized artifact and a metrics report.
  2. GIVEN a fixed seed, WHEN run twice, THEN identical splits and identical metrics result (M6).
  3. GIVEN the split, WHEN inspected, THEN the severe/uncomplicated ratio is preserved in both train and test (stratification verified).
- **Telemetry (training logs):** `training_run{n_train,n_test,severe_ratio,params,metrics}`.

### FR-008 — Model Evaluation & Reporting
- **Description / why:** Quantify performance on held-out data, with emphasis on severe-class recall. `[Src §3 Metrics]`
- **Behavior:** On the 20% test set, compute accuracy, precision, recall, F1, and the confusion matrix `[Src §3 Metrics]`. Report **severe-class recall** as the headline metric. (Recommended) stratified k-fold cross-validation to confirm stability on 337 rows `[Src §3 pseudocode Step 8; Assumption gap G-6]`.
- **Acceptance criteria:**
  1. GIVEN a trained model, WHEN evaluated, THEN accuracy/precision/recall/F1 and a confusion matrix are produced for the test set.
  2. GIVEN the report, WHEN read, THEN severe-class recall is reported explicitly (not just overall accuracy).
  3. GIVEN reported metrics, WHEN cross-referenced, THEN the confusion matrix is consistent with the reported precision/recall (guards the metric↔matrix mismatch risk, G-7).
- **Telemetry:** `evaluation_report{metrics, confusion_matrix}`.

### FR-009 — Model Loading & Serving in Streamlit
- **Description / why:** Make the serialized model available to the app efficiently and safely. `[Src §1 Abstract]`
- **Behavior:** Load `model.pkl` once via `st.cache_resource`; validate the **feature-order contract** against the UI's input assembly at startup; fail loudly on mismatch or version skew. Only load artifacts from a trusted local path (Pickle deserialization is code-execution — never load untrusted files) `[Industry standard]`.
- **Acceptance criteria:**
  1. GIVEN the app starts, WHEN the model loads, THEN it is cached and reused across reruns/users.
  2. GIVEN a feature-order mismatch, WHEN loading, THEN the app refuses to serve predictions and shows an error.
  3. GIVEN a missing artifact, WHEN loading, THEN the app degrades gracefully with an operator-facing message.
- **Telemetry:** `model_loaded{version}`, `model_load_failed{reason}`.

### FR-010 — Prediction Logging (anonymous) — *Should*
- **Description / why:** Support monitoring and future improvement without collecting PII. `[Src §3 Ethics]`
- **Behavior:** Optionally log timestamp, input vector, predicted label, and probability — **no names, contacts, or identifiers** `[Src §3 Ethics]`. Logging is off by default and clearly disclosed if enabled.
- **Acceptance criteria:**
  1. GIVEN logging enabled, WHEN a prediction is made, THEN an anonymous record is stored with no identifiers.
  2. GIVEN logging disabled (default), WHEN predictions run, THEN nothing is persisted.
  3. GIVEN stored logs, WHEN inspected, THEN they contain no personally identifiable information.
- **Telemetry:** `prediction_logged{enabled}`.

### FR-011 — About / Model Card & Provenance
- **Description / why:** Disclose dataset, model, intended use, and limitations. `[Src §3.4, §3 Ethics]`
- **Behavior:** A page stating: dataset source (Adeboye, Abimbola & Folorunso, 2020, *Data in Brief*, 337 records, Federal Polytechnic Ilaro Medical Centre) `[Src §3.4]`; model (XGBoost), intended use (triage aid), limitations (small dataset, single-site, severity-only), and ethics/approval (CULREC; fully anonymised data) `[Src §3 Ethics]`.
- **Acceptance criteria:**
  1. GIVEN the About page, WHEN opened, THEN dataset provenance and the 337-record/single-site context are stated.
  2. GIVEN the About page, WHEN opened, THEN intended use and limitations are stated plainly.
  3. GIVEN the About page, WHEN opened, THEN the ethics approval and anonymisation are noted.
- **Telemetry:** `about_viewed`.

### FR-012 — Reset / New Prediction
- **Description / why:** Let a health worker clear inputs and assess the next patient quickly. `[Industry standard]`
- **Acceptance criteria:**
  1. GIVEN a result, WHEN "new prediction" is clicked, THEN all inputs reset to defaults.
  2. GIVEN a reset, WHEN performed, THEN no prior patient's inputs persist in the session.
  3. GIVEN rapid successive predictions, WHEN performed, THEN each is independent.
- **Telemetry:** `prediction_reset`.

---

## 5. Information Architecture & Navigation

### 5.1 Sitemap (Streamlit multipage)
```
/ (app.py)                  → loads model (cache_resource), theming, first-run notice
├── Predict (default)        → symptom/demographic form + Predict button   (FR-001,005)
├── Result                   → label + confidence + disclaimer + referral  (FR-002,003,004,006,012)
├── About / Model Card       → dataset provenance, intended use, limits     (FR-011)
└── Evaluation (operator)    → metrics + confusion matrix                   (FR-008)
   (Training is a CLI/offline script, not a page — FR-007)
```
Maps to the thesis flow: enter symptoms → immediate prediction with confidence cue, served from a serialized model `[Src §1 Abstract]`.

### 5.2 Navigation rules
- Predict is the landing page; Result renders inline after submit (or as a dedicated page).
- The disclaimer is present on Predict and Result (defense in depth, FR-004).
- Evaluation page is operator-facing; not linked in the primary patient/health-worker flow `[Assumption]`.
- No login on inference pages; no deep links carry patient data (no PII in URLs) `[Src §3 Ethics]`.

---

## 6. UX & Content Specifications

### 6.1 Per-screen specs

| Screen | Purpose | Primary actions | Components | Layout |
|---|---|---|---|---|
| Predict | Capture inputs | Predict, reset | age input, gender toggle, 15 symptom checkboxes, disclaimer banner | Single column, grouped symptoms; mobile-first |
| Result | Communicate prediction | New prediction, view explanation | severity label, confidence %, qualitative band, disclaimer, referral box, (optional) top features | Result card + persistent disclaimer |
| About / Model Card | Disclose provenance & limits | — | provenance text, intended-use, limitations, ethics | Prose |
| Evaluation (operator) | Show performance | — | metrics table, confusion-matrix heatmap | Two-column |

### 6.2 Content states
- **Empty:** Predict with defaults (all symptoms off, age blank) and a "enter symptoms to begin" hint.
- **Loading:** `st.spinner("Analysing symptoms…")` during inference (sub-second, but visible feedback).
- **Result — severe:** red-accented card, urgent-referral prompt (FR-004), confidence shown.
- **Result — uncomplicated:** neutral card, still reminds the user to confirm clinically.
- **Error copy:** "The prediction model could not be loaded — contact the administrator." / "Please enter a valid age (0–120)." / "No symptoms selected — this result is low-confidence."

### 6.3 Accessibility (WCAG 2.1 AA checklist)
- [ ] All inputs labelled; checkboxes keyboard-operable in logical order.
- [ ] Severity is **not conveyed by colour alone** — always paired with text ("SEVERE"/"UNCOMPLICATED").
- [ ] Contrast ≥ 4.5:1; touch targets ≥ 44×44 px for field use on phones `[Src §1.2 low-resource]`.
- [ ] Confidence band has a text label, not just a coloured bar.
- [ ] Disclaimer reachable by screen readers and visible without horizontal scroll on mobile.
- [ ] Plain-language copy for non-technical and varied-literacy users `[Src §1.5]`.

---

## 7. Data Model & Storage

### 7.1 Dataset schema (training input) `[Src §3.4]`

| Field | Type | Encoding | Notes |
|---|---|---|---|
| age | integer | years | demographic feature |
| gender | integer | 0=male, 1=female (ordinal) | demographic feature |
| fever, cold, rigor, fatigue, headache, bitter_tongue, vomiting, diarrhoea, convulsion, anaemia, jaundice, cocacola_urine, hypoglycaemia, prostration, hyperpyrexia | integer | 0=absent, 1=present (binary) | 15 symptom features |
| severity (target) | integer | 0=uncomplicated, 1=severe | supervised binary label |

- **Records:** 337 patients, single site (Federal Polytechnic Ilaro Medical Centre, Ogun State), 4-week window `[Src §3.4]`.
- **Preprocessing:** minimal — already numerically encoded; check missing/inconsistent; retain symptom+demographic fields as inputs; stratified 80:20 split `[Src §3.4, §3 pseudocode]`.

### 7.2 Model artifact (`model.pkl`)

| Element | Purpose |
|---|---|
| `estimator` | fitted XGBoost classifier |
| `feature_order` | list of feature names in training order (contract for FR-001/009) `[Industry standard]` |
| `threshold` | decision threshold (default 0.5, tunable) `[Src §3 pseudocode]` |
| `version`, `trained_at` | provenance |
| `metrics` | accuracy/precision/recall/F1, confusion matrix, severe-class recall |
| `dataset_ref` | "Adeboye et al. (2020), Data in Brief, n=337" |

### 7.3 Feature-order contract (Pydantic-style)
```python
from pydantic import BaseModel, conint

FEATURE_ORDER = [
    "age","gender","fever","cold","rigor","fatigue","headache","bitter_tongue",
    "vomiting","diarrhoea","convulsion","anaemia","jaundice","cocacola_urine",
    "hypoglycaemia","prostration","hyperpyrexia",
]

Bin = conint(ge=0, le=1)

class PatientInput(BaseModel):
    age: conint(ge=0, le=120)
    gender: Bin
    fever: Bin; cold: Bin; rigor: Bin; fatigue: Bin; headache: Bin
    bitter_tongue: Bin; vomiting: Bin; diarrhoea: Bin; convulsion: Bin
    anaemia: Bin; jaundice: Bin; cocacola_urine: Bin; hypoglycaemia: Bin
    prostration: Bin; hyperpyrexia: Bin

    def to_vector(self):
        d = self.model_dump()
        return [[d[f] for f in FEATURE_ORDER]]
```

### 7.4 Persistence, retention, PII
- **Inference time:** no patient data persisted by default (FR-010 off) `[Src §3 Ethics]`.
- **If logging enabled:** anonymous rows only (no names/contacts/IDs); operator-disclosed.
- **Training data:** fully anonymised public dataset; held under its licence/usage terms; no re-identification attempted `[Src §3 Ethics]`.
- **Model artifact:** version-controlled, integrity-checked; loaded only from a trusted path (§11).

---

## 8. APIs & Integrations

> Inference runs **in-process** (the model is loaded inside the Streamlit app); there is no external prediction service. The "contracts" below are the internal service-layer functions.

### 8.1 Internal service contracts

| Service fn | Inputs | Returns | Errors |
|---|---|---|---|
| `model.load(path)` | artifact path | loaded model + metadata | `ArtifactMissing`, `FeatureContractMismatch`, `VersionSkew` |
| `predict.severity(PatientInput)` | validated input | `{label, probability_severe}` | `ModelNotLoaded`, `ValidationError` |
| `explain.contributions(input)` | validated input | top features | `ExplanationUnavailable` |
| `train.run(dataset_path, params)` | data + hyperparams | `model.pkl` + report | `DataError`, `ImbalanceWarning` |
| `evaluate.report(model, test_set)` | model + test | metrics + confusion matrix | — |

### 8.2 Third-party
- **None required at inference.** Optional: an analytics sink for anonymous telemetry (§12). No payment, auth, or external medical APIs. `[Assumption]`

---

## 9. Python + Streamlit Implementation Plan

### 9.1 Architecture (textual)
```
[ Browser ]
    │  HTTPS (TLS at reverse proxy / platform)
    ▼
[ Streamlit app (presentation) ]   app.py + pages/  + components/
    │  typed calls
    ▼
[ Inference service ]              services/predict.py  (loads model via cache_resource)
    │
    ▼
[ Model artifact ]                model.pkl  (XGBoost + feature contract + metadata)

[ Offline ]  train.py  →  reads dataset/  →  writes model.pkl + reports/
```
Three logical layers — UI, inference service, model artifact — mirror the thesis pipeline (data → model → deployment) `[Src §3.2 schematic]`.

### 9.2 Project structure
```
/app.py                      # router, theme, model load, first-run disclaimer
/pages/
    1_Predict.py             # FR-001, FR-005
    2_About.py               # FR-011
    3_Evaluation.py          # FR-008 (operator)
/components/
    symptom_form.py          # input widgets + validation
    result_card.py           # label + confidence + disclaimer + referral
/services/
    predict.py               # load + infer + threshold
    explain.py               # feature contributions (optional)
/ml/
    train.py                 # FR-007 pipeline (CLI)
    evaluate.py              # FR-008 metrics + confusion matrix
    schema.py                # FEATURE_ORDER + PatientInput
/data/                       # dataset (gitignored if licence requires)
/artifacts/model.pkl         # serialized model
/reports/                    # metrics, confusion matrix images
/tests/
/.streamlit/config.toml
pyproject.toml
```

### 9.3 State management (`st.session_state`)
- Keys: `inputs` (current form), `last_result`, `first_run_seen`. Cleared on reset (FR-012); never holds identifiers.

### 9.4 Caching
- `st.cache_resource`: the loaded model (one per process; validates feature contract on load, FR-009).
- `st.cache_data`: static content (model-card text, evaluation report) with no TTL or long TTL.
- Inference itself is not cached (each patient is distinct).

### 9.5 Long-running tasks
- Training is **offline** (`python ml/train.py`), not in the request path. In-app inference is sub-second; show a brief spinner (§6.2).

### 9.6 Secrets & config
- `st.secrets`/env for `MODEL_PATH`, `LOG_PREDICTIONS` (default false), `DECISION_THRESHOLD`. No secrets in code.

### 9.7 Minimal skeletons

`services/predict.py`:
```python
import pickle, streamlit as st
from ml.schema import FEATURE_ORDER, PatientInput

class ModelNotLoaded(Exception): ...
class FeatureContractMismatch(Exception): ...

@st.cache_resource
def load_model(path: str):
    with open(path, "rb") as f:           # trusted path only (see §11)
        bundle = pickle.load(f)
    if bundle["feature_order"] != FEATURE_ORDER:
        raise FeatureContractMismatch(
            "UI feature order does not match the trained model")
    return bundle

def predict_severity(bundle, inp: PatientInput):
    proba = float(bundle["estimator"].predict_proba(inp.to_vector())[0][1])
    label = "severe" if proba >= bundle.get("threshold", 0.5) else "uncomplicated"
    return {"label": label, "probability_severe": proba}
```

`ml/train.py` (pipeline core):
```python
import pickle, pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix)
from ml.schema import FEATURE_ORDER

def run(dataset_path: str, out_path: str, seed: int = 42, threshold: float = 0.5):
    df = pd.read_csv(dataset_path)
    X, y = df[FEATURE_ORDER], df["severity"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=seed)  # stratified 80:20
    pos_weight = (ytr == 0).sum() / max((ytr == 1).sum(), 1)  # imbalance (G-3)
    clf = XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3,
        subsample=0.9, colsample_bytree=0.9,
        reg_alpha=0.0, reg_lambda=1.0, min_child_weight=1,
        scale_pos_weight=pos_weight, eval_metric="logloss")
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "accuracy": accuracy_score(yte, pred),
        "precision_severe": precision_score(yte, pred, pos_label=1, zero_division=0),
        "recall_severe": recall_score(yte, pred, pos_label=1, zero_division=0),
        "f1_severe": f1_score(yte, pred, pos_label=1, zero_division=0),
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
    }
    with open(out_path, "wb") as f:
        pickle.dump({"estimator": clf, "feature_order": FEATURE_ORDER,
                     "threshold": threshold, "metrics": metrics,
                     "dataset_ref": "Adeboye et al. (2020), n=337"}, f)
    return metrics
```

### 9.8 Testing
- **Unit (`pytest`):** schema validation (age bounds, binary symptoms), threshold logic, feature-contract guard, metric computation on a tiny fixture.
- **ML checks:** stratification preserves class ratio; fixed seed → identical metrics (M6); confusion matrix consistent with precision/recall (guards G-7).
- **E2E smoke (Playwright):** load app → enter symptoms → see label+confidence+disclaimer → reset. Negative: missing model artifact → graceful error.

### 9.9 Performance & reproducibility
- Inference p95 < 1.0 s (M4); model loaded once (cache_resource). Fix `random_state` end-to-end (M6) `[Src §3 pseudocode]`.

### 9.10 Locale
- English; clinical terms paired with plain-language explanations for non-specialist users `[Src §1.5]`.

---

## 10. Non-Functional Requirements

| NFR | Requirement | Threshold | Verification |
|---|---|---|---|
| Predictive safety | High recall on severe class `[Src §3 Recall]` | M1 ≥ 0.90 | Held-out eval + (recommended) k-fold |
| Predictive quality | Strong overall performance | M2/M3 targets | Test-set metrics |
| Usability | Usable by non-technical workers `[Src §1.2, Obj 3]` | ≥80% task success in usability test | Heuristic + user test |
| Responsiveness | Works on phone & desktop browsers `[Src §1 Scope web-based]` | usable 360px–1440px | Device matrix |
| Latency | Prompt prediction | p95 < 1.0 s (M4) | Timing test |
| Reproducibility | Deterministic training `[Src §3 pseudocode]` | identical metrics on re-run (M6) | CI re-run |
| Reliability | Graceful failure if artifact missing | no fabricated results | Fault-injection test |
| Maintainability | Modular UI/service/ML separation | layered structure §9.2 | Lint + review |
| Safety/ethics | Disclaimer on every result `[Src §1 Scope]` | M5 = 100% | UI audit |
| Privacy | No PII collected/stored `[Src §3 Ethics]` | 0 identifiers persisted | Data audit |

---

## 11. Security & Privacy

### 11.1 Threat model (STRIDE)

| Threat | Example | Mitigation |
|---|---|---|
| **S**poofing | — (no accounts at inference) | N/A; operator tasks run offline `[Assumption]` |
| **T**ampering | Swapped/poisoned model artifact | Load only from a trusted path; integrity check (hash) + version on `model.pkl` `[Industry standard]` |
| **R**epudiation | Disputed prediction | Optional anonymous logging (FR-010) with timestamp |
| **I**nfo disclosure | Leaking patient data | Collect/store no PII; no data in URLs `[Src §3 Ethics]` |
| **D**enial of service | Inference flooding | Lightweight in-process inference; platform rate limits |
| **E**levation | Untrusted Pickle → code execution | **Never deserialize untrusted artifacts**; restrict artifact source to maintainers `[Industry standard]` |

### 11.2 Key safeguards
- **Pickle caution:** deserialization executes code — only the maintainer's vetted `model.pkl` is loaded; the app rejects artifacts from unknown sources (FR-009).
- **No PII:** symptoms/age/gender are entered transiently; nothing identifiable is stored `[Src §3 Ethics]`.
- **Transport:** TLS terminated at the reverse proxy / hosting platform.
- **Dependency hygiene:** `pip-audit` in CI; pinned versions; SBOM per release `[Industry standard]`.

### 11.3 Responsible-use guardrails
- Persistent disclaimer + severe-case referral (FR-004); model card states limitations and intended use (FR-011); no treatment/dosage output (out of scope).

---

## 12. Analytics & Experimentation

### 12.1 Event taxonomy (anonymous only)

| Event | When | Properties |
|---|---|---|
| `prediction_made` | inference completes | label, probability_bucket, threshold |
| `severe_referral_shown` | severe result | — |
| `confidence_shown` | result render | band |
| `input_validation_failed` | bad input | reason |
| `model_loaded` / `model_load_failed` | startup | version / reason |
| `about_viewed` | About opened | — |

### 12.2 Dashboards & guardrails
- **Usage:** predictions/day, share predicted severe, input distributions.
- **Guardrails:** `model_load_failed` rate, validation-failure rate, latency p95 (M4), disclaimer-render rate (M5 = 100%).
- **Model monitoring:** if any labelled outcomes become available later, track severe-class recall drift as the headline guardrail `[Industry standard]`.

### 12.3 Experimentation
- A/B testing is **not** appropriate for the clinical output (safety) `[Assumption]`. Permissible experiments are confined to **decision-threshold tuning** evaluated offline against severe-class recall/precision trade-offs (G-5), and UI-copy clarity tests that do not alter predictions.

---

## 13. Rollout & Operations

### 13.1 Environments & flags
- `dev` (local), `staging` (seeded artifact), `prod`. Flags: `LOG_PREDICTIONS` (default off), `SHOW_EXPLANATION` (FR-006), `DECISION_THRESHOLD`.

### 13.2 Deployment options
- **Option A — Streamlit Community Cloud (demo/evaluation):** push repo + `model.pkl` (or fetch from storage) → connect app → set `MODEL_PATH`, `DECISION_THRESHOLD` in Secrets → deploy. Suits the project evaluation `[Src §1 Obj 5]`.
- **Option B — Docker on a VM (production):** `python:3.11-slim` image installing `pyproject` + XGBoost, `EXPOSE 8501`, `CMD streamlit run app.py`; reverse proxy (nginx/Caddy) terminating TLS; mount `artifacts/` read-only.

### 13.3 CI/CD (GitHub Actions)
`lint (ruff)` → `type-check (mypy)` → `test (pytest)` → `ml-validate` (run `train.py` on the dataset, assert M1/M2 thresholds and reproducibility) → `security (pip-audit)` → `build (docker)` → `deploy` (staging → prod with manual approval). The model is **versioned**; deploy ships a known artifact + its metrics report.

### 13.4 Monitoring & runbooks
- Alerts: model-load failures, latency > 1 s p95, validation-failure spikes.
- Runbooks: (a) artifact missing/corrupt → restore last good `model.pkl` from versioned storage; (b) feature-contract mismatch after a UI change → re-align `FEATURE_ORDER` or retrain; (c) suspected performance drift → re-evaluate on a fresh labelled sample before adjusting threshold.

---

## 14. Timeline & Resourcing

| Milestone | Deliverable | Depends on | Size |
|---|---|---|---|
| M0 Setup | Repo scaffold, schema, feature contract | — | S |
| M1 Data | Load + validate dataset, stratified split (FR-007 steps 1–3) | M0 | S |
| M2 Model | Train XGBoost + imbalance handling, serialize (FR-007) | M1 | M |
| M3 Evaluate | Metrics + confusion matrix + recall focus (FR-008) | M2 | S |
| M4 App | Predict/Result/About pages, disclaimer, serving (FR-001–005, 009, 011, 012) | M2 | M |
| M5 Hardening | Validation, error states, optional explanation/logging (FR-005, 006, 010) | M4 | S |
| M6 Verify | Usability + reproducibility + safety audit (M1–M6 metrics) | M3, M5 | M |

**Critical path:** M0→M1→M2→M3 (model + metrics) gate M4 (app) and M6 (verification).

### 14.1 Risks (likelihood × impact)

| Risk | L | I | Mitigation |
|---|---|---|---|
| Small/imbalanced dataset (337) hurts severe-class recall | H | H | `scale_pos_weight`/threshold tuning; stratified k-fold; report honest limits |
| Over-reliance on a triage aid as diagnosis | M | H | Persistent disclaimer + referral (FR-004); model card (FR-011) |
| UI symptom set drifts from trained features | M | H | Feature-contract guard at load (FR-009); single `FEATURE_ORDER` source |
| Untrusted Pickle artifact | L | H | Load only maintainer-vetted artifact; integrity check |
| Reported metrics inconsistent with confusion matrix | M | M | CI consistency check (G-7) |
| Evaluation figures left blank in write-up | H | M | Fill from actual run before submission (G-1) |

---

## 15. Traceability & Coverage

### 15.1 Coverage matrix

| Source requirement | PRD section(s) | Feature ID | Acceptance tests |
|---|---|---|---|
| Collect & preprocess dataset (Obj 1) §3.4 | §7, §9.7 | FR-007 | FR-007.1–3 |
| Select relevant symptom features (Obj 2) §3.4 | §7.1, §7.3 | FR-001, FR-007 | FR-001.1, FR-007.* |
| User-friendly input interface (Obj 3) | §4, §6 | FR-001, FR-003, FR-012 | FR-001/003/012 |
| Train & implement ensemble model (Obj 4) §3.5 | §7.2, §9 | FR-002, FR-007, FR-009 | FR-002/007/009 |
| Evaluate with standard metrics (Obj 5) §3 Metrics | §10, §13.3 | FR-008 | FR-008.1–3 |
| Confidence cue §1 Abstract | §4, §6 | FR-003 | FR-003.1–3 |
| Triage-aid, not diagnosis §1 Scope | §1 framing, §6, §11.3 | FR-004 | FR-004.1–3 |
| Severe vs. uncomplicated, binary §3.4 | §1.4, §7.1 | FR-002 | FR-002.1–2 |
| Stratified 80:20, fixed seed §3 pseudocode | §7.1, §9.7 | FR-007 | FR-007.2–3 |
| Serialize (Pickle) + Streamlit serving §1 Abstract, §3 pseudocode | §7.2, §9 | FR-009 | FR-009.1–3 |
| Recall priority on severe §3 Recall | §1.5, §10 | M1, FR-008 | FR-008.2 |
| Dataset provenance & ethics §3.4, §3 Ethics | §7.4, §11 | FR-011 | FR-011.1–3 |

### 15.2 Gaps & assumptions

| ID | Item | Type | Owner | Due |
|---|---|---|---|---|
| G-1 | Evaluation figures are placeholders in the abstract ("accuracy __%…"); must be filled from the actual run | Gap | Researcher | Before M6 / submission |
| G-2 | Scope lists illustrative symptoms (chills, sweating, nausea) absent from the dataset; the UI must collect the dataset's exact 15 features | Gap → UI contract | Eng | M4 |
| G-3 | Class-imbalance handling beyond stratification not specified; recall-critical on 337 rows | Assumption → method | Researcher | M2 |
| G-4 | Research Design/Methodology mention an ensemble of "several classifiers (voting/boosting)", but the implemented model is XGBoost alone (itself a boosting ensemble) — clarify framing | Assumption | Researcher | M2 |
| G-5 | Decision threshold fixed at 0.5 in pseudocode; a recall-first triage tool may need a lower threshold | Assumption | Researcher | M3 |
| G-6 | Only an 80:20 split is specified; k-fold cross-validation marked "optional" — recommended on a 337-row set | Assumption | Researcher | M3 |
| G-7 | Reported metrics must be reconciled with the confusion matrix to avoid a metric↔matrix mismatch | Gap → QA | Researcher | M3 |
| G-8 | Gender encoded ordinally (0/1); confirm no unintended ordinality effect — acceptable for tree models | Assumption | Eng | M2 |

---

## 16. Appendix

### 16.1 Glossary

| Term | Definition |
|---|---|
| Severity (target) | Whether malaria is severe (1) or uncomplicated (0) `[Src §3.4]` |
| Triage aid | A tool that flags likely-severe cases for referral, not a diagnosis `[Src §1 Scope]` |
| XGBoost | Gradient-boosting ensemble of shallow decision trees `[Src §3.5]` |
| Recall (severe) | Share of true severe cases the model catches — the key safety metric `[Src §3 Recall]` |
| Confusion matrix | Table of TP/TN/FP/FN counts `[Src §3]` |
| Feature contract | The fixed feature order shared by training and the UI |
| Confidence cue | Predicted severe-class probability shown to the user `[Src §1 Abstract]` |

### 16.2 ASCII wireframes

Predict:
```
┌──────────────────────────────────────────────┐
│ Malaria Severity Triage Aid                    │
│ ⚠ Preliminary triage only — not a diagnosis.   │
│ Age [ 24 ]   Gender ( )Male (•)Female          │
│ Symptoms:                                       │
│  [x] Fever     [ ] Cold     [x] Headache        │
│  [x] Vomiting  [x] Anaemia  [ ] Jaundice  …(15) │
│ [ Predict ]   [ Reset ]                          │
└──────────────────────────────────────────────┘
```
Result (severe):
```
┌──────────────────────────────────────────────┐
│ Prediction: SEVERE        Confidence: 88% (high)│
│ ▰▰▰▰▰▰▰▰▱▱                                       │
│ ⚠ URGENT: refer this patient for clinical care  │
│   and laboratory confirmation now.              │
│ ⓘ This is a triage aid, not a diagnosis.        │
│ Top contributors: anaemia, prostration, fever   │
│ [ New prediction ]                              │
└──────────────────────────────────────────────┘
```

### 16.3 `.streamlit/config.toml`
```toml
[server]
enableCORS = false
enableXsrfProtection = true

[theme]
primaryColor = "#c0392b"   # severity-aware accent
base = "light"
```

### 16.4 `requirements.txt`
```
streamlit>=1.36
xgboost>=2.0
scikit-learn>=1.4
pandas>=2.2
numpy>=1.26
pydantic>=2.7
shap>=0.45          # optional, FR-006 explanations
matplotlib>=3.8     # confusion-matrix plot
pytest>=8.0
pytest-cov>=5.0
playwright>=1.44
pip-audit>=2.7
ruff>=0.5
mypy>=1.10
```

### 16.5 Sample `.env` keys (names only)
```
MODEL_PATH=
DECISION_THRESHOLD=
LOG_PREDICTIONS=
SHOW_EXPLANATION=
```

---

## Final checklist
- [x] All source-doc objectives represented and traceable (§15.1 maps each thesis objective + scope + methodology + metrics to an FR/NFR and tests).
- [x] All features have acceptance criteria (GIVEN-WHEN-THEN) and telemetry (§4).
- [x] Python/XGBoost/Streamlit plan is implementable: training pipeline (§9.7), serving with `cache_resource` + feature contract (§9.4/FR-009), tests (§9.8), deploy (§13.2).
- [x] Safety, privacy, accessibility, performance, and reproducibility targets specified (§10, §11, §6.3, M-metrics).
- [x] Risks, open questions, and owners listed (§14.1, §15.2) — including the blank evaluation figures and symptom-set mismatch.
