# 🚀 FraudSenseXAI — Advanced Fraud Detection & Explainability Platform

<!-- Project Banner -->
<p align="center">
  <img src="assets/fraudsense_banner.png" alt="FraudSenseXAI banner" width="100%">
</p>

<!-- Badges -->
<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-blue">
  <img alt="Flask" src="https://img.shields.io/badge/Flask-API-green">
  <img alt="Explainable AI" src="https://img.shields.io/badge/Explainable%20AI-LIME%20%7C%20SHAP%20%7C%20DiCE-orange">
  <img alt="Deployed" src="https://img.shields.io/badge/Deployed-Heroku-purple">
  <img alt="CI/CD" src="https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-black">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-lightgrey">
</p>


FraudSenseXAI is a production-ready fraud detection and explainability platform that integrates  
multi-model ML pipelines, multi-method XAI, graph-based interpretability, counterfactual reasoning,  
and real-time visual analytics. It was originally developed as part of an MSc research project and  
has since evolved into a sophisticated, end-to-end AI system suitable for high-stakes financial and  
regulatory environments.

---

## Reproducing the validation

Open [model training.ipynb](model%20training.ipynb) from the repository root. The notebook reserves 20% of unique exact-feature groups for testing, keeping all duplicate observations together. It compares nine classifier and sampler combinations across the same ten stratified group folds. Scaling and resampling run only on each fold's training rows. Validation and test rows retain their original observations and class imbalance.

The notebook ranks candidates by mean average precision across folds, refits the selected pipeline on the training partition and evaluates it on the holdout. Earlier scores from before this correction are obsolete. New results go to `validation_results/` so the existing application models stay unchanged.

Run `python -m unittest -v test_cross_validation` to check fold isolation, sampling and summary statistics.

## 🔎 Overview

FraudSenseXAI goes far beyond traditional “ML + LIME/SHAP demos.”  
It provides:

- **Real-time fraud prediction**
- **Local, global, and counterfactual explanations**
- **Feature-interaction networks with community detection**
- **Narrative-level interpretability for decision makers**
- **Interactive visual analytics returned as Plotly JSON**
- **A Heroku-deployed inference API with CI/CD automation**

The result is a transparent, auditable, and user-friendly explainable AI system.

---

## ✨ Key Capabilities

### 🔥 1. Multi-Model Fraud Detection Engine
FraudSenseXAI ships with three independently trained pipelines:

| Model | Resampling Strategy | Purpose |
|-------|---------------------|---------|
| Random Forest | ADASYN | High recall on imbalanced data |
| Gradient Boosting | SMOTE | Strong feature interaction capture |
| MLP Neural Network | SMOTETomek | Nonlinear pattern learning |

All pipelines use the same feature-engineering logic at inference time.

---

### 🧠 2. Full-Stack Explainable AI Engine  
The system includes **local, global, and counterfactual explanations**.

#### **Local Explanations**
- LIME (Tabular)
- Kernel SHAP targeting fraud probability
- ELI5 feature-weight reasoning

#### **Global Explanations**
- Tree SHAP interaction values  
- Top driver features  
- Interaction heatmaps  

#### **Counterfactual Explanations (DiCE)**
- Bounded search for valid hypothetical transactions that flip a prediction
- Counterfactual radar charts  
- Side-by-side value comparisons  
- Natural-language “what to change” narratives  

---

### 🕸️ 3. Graph-Based Interpretability  
FraudSenseXAI includes advanced network analysis rarely found in XAI systems:

- Feature-interaction graphs using **NetworkX**
- **Louvain community detection** for clustering
- Interaction strength visualisation (Plotly + Matplotlib)
- Identification of hidden feature relationships

The API graphs describe local feature interactions for one transaction.
Research helpers also support dataset-level analysis.

---

### 📊 4. Interactive Visual Analytics
The system returns every explanation as **Plotly JSON**, including:

- LIME feature bar charts  
- SHAP value plots  
- SHAP interaction graphs  
- Counterfactual radar charts  
- Counterfactual bar comparisons  
- Clustered feature-interaction networks  

This enables seamless UI integration while keeping the backend fully API-driven.

---

### ⚙️ 5. Production API with Real-Time Explainability

A single endpoint provides the full analysis:

```
POST /predict_and_explain
```

The API returns:

- Prediction outcome  
- Explanation text (LIME or SHAP)  
- Feature-influence summaries  
- Validated model-conditional counterfactual comparisons
- Interaction network structures  
- Plotly visualisation JSON  
- Attribution and unique-pair interaction metadata

---

### 🚀 6. Deployment & CI/CD Pipeline

- **Heroku** — hosts the Flask API  
- **GitHub Actions** — automates build + deploy  
- **Hugging Face Spaces** — hosts the interactive UI  
- **Gradio** — enables easy end-user experimentation  

This ensures reproducible deployment and streamlined updates.

---

## 🧰 Technology Stack

### **Backend / ML**
- Python  
- Flask (API)  
- scikit-learn  
- SHAP, LIME, DiCE, ELI5  
- NetworkX + Louvain community detection  

### **Frontend / Visualization**
- Plotly  
- Bootstrap  
- Gradio (prototype UI)

### **Infrastructure**
- Heroku  
- GitHub Actions CI/CD  
- Hugging Face Spaces  

---

## 🧩 Architecture Diagram

<p align="center">
  <img src="assets/fraudsense_architecture.png" alt="FraudSenseXAI architecture diagram" width="900">
</p>


## 🏗️ System Architecture

```text
                          ┌───────────────────────────────┐
                          │         User Interface         │
                          │   (HuggingFace / Gradio / UI) │
                          └──────────────┬────────────────┘
                                         │ JSON Request
                                         ▼
                          ┌───────────────────────────────┐
                          │        Flask API Layer         │
                          │         /predict_and_explain   │
                          └──────────────┬────────────────┘
                                         │
                                         ▼
                         ┌──────────────────────────────────┐
                         │       Model Selection Engine      │
                         │  RFC / GBC / MLP Pipelines        │
                         └──────────────┬────────────────────┘
                                         │
                                         ▼
                 ┌────────────────────────────────────────────────────┐
                 │              Explainability Engine                 │
                 │────────────────────────────────────────────────────│
                 │  • LIME (local)                                    │
                 │  • SHAP (local + global + interactions)            │
                 │  • DiCE (counterfactuals)                          │
                 │  • ELI5 (rule-based)                               │
                 │  • NetworkX (interaction graph + Louvain)          │
                 └──────────────┬─────────────────────────────────────┘
                                 │
                                 ▼
                     ┌─────────────────────────────────┐
                     │    Visualisation Generator       │
                     │ (Plotly JSON – UI-ready output) │
                     └─────────────────────────────────┘
```

---

## 🌐 Live Demo

Hugging Face Space: 👉 https://huggingface.co/spaces/Othniel74/Fraudsense-v1  
Heroku API: https://fraudxai-sense-15ee3d1f35e7.herokuapp.com/predict_and_explain

---

## ⭐ Repo Badges

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Flask](https://img.shields.io/badge/Flask-API-green)
![XAI](https://img.shields.io/badge/Explainable%20AI-LIME%20%7C%20SHAP%20%7C%20DiCE-orange)
![Heroku](https://img.shields.io/badge/Deployed-Heroku-purple)
![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-black)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📄 Citation (Optional)

If you use FraudSenseXAI in your research, please cite:

```
Obasi, C. O. (2024). FraudSenseXAI: A Multi-Method Explainability Platform for Fraud Detection.
```

## 🔌 API Documentation

### Base URL
- **Heroku (API):*https://fraudxai-sense-15ee3d1f35e7.herokuapp.com/predict_and_explain*
- **Hugging Face demo:** https://huggingface.co/spaces/Othniel74/Fraudsense-v1

### Endpoints

#### `GET /`
Returns a simple landing page describing the project.

#### `POST /predict_and_explain`
Runs inference and returns explainability artefacts + Plotly JSON visualisations.

The request now requires the **observed ending balance** `newbalanceOrig`.
Existing clients must add this field. The API does not estimate it from the
transaction amount: training uses the observed balance change, which need not
equal the amount. This endpoint therefore requires post-transaction balance data.

The supported transaction types are `Transfer` and `Cash Out` (case-insensitive;
`TRANSFER` and `CASH_OUT` are also accepted). Payment, Cash In, and other types
are rejected because the supplied models were trained on the outgoing transaction
subset. Both supported types use the training encoding `type = 1`.

All seven request fields shown below are required. Model and method names must
match the supported choices. `step` must be an integer at least 1; `amount` must
be positive; balances must be nonnegative, with `newbalanceOrig <= oldbalanceOrg`.
Numeric values must be finite JSON numbers; numeric strings and booleans are
rejected. Inputs that overflow the derived ratios or the model's numeric range
are also rejected, including overflow after fitted scaling.

Feature engineering uses `bal_chg = newbalanceOrig - oldbalanceOrg`, the
zero-starting-balance flag, `amount / oldbalanceOrg`, and `bal_chg / amount`.
The zero-balance amount ratio is 0, matching the stored training data. The eight
features are always supplied in the fitted models' column order.

Validation failures return HTTP 400 with `error` and a field-keyed `details`
object. Malformed JSON returns 400, a non-JSON content type returns 415, and GET
requests to this endpoint return 405. No model or explainer is called for an
invalid request.

##### Request body (JSON)
```json
{
  "selected_model": "Random Forest",
  "selected_interpretability_method": "LIME",
  "step": 181,
  "transaction_type": "Transfer",
  "amount": 2500,
  "oldbalanceOrg": 5000,
  "newbalanceOrig": 2500
}
```

##### Example `curl`
```bash
curl -X POST "https://<YOUR-HEROKU-APP>.herokuapp.com/predict_and_explain"   -H "Content-Type: application/json"   -d '{
    "selected_model":"Random Forest",
    "selected_interpretability_method":"LIME",
    "step":181,
    "transaction_type":"Transfer",
    "amount":2500,
    "oldbalanceOrg":5000,
    "newbalanceOrig":2500
  }'
```

##### Example Python client
```python
import requests

url = "https://fraudxai-sense-15ee3d1f35e7.herokuapp.com/predict_and_explain"
payload = {
    "selected_model": "Random Forest",
    "selected_interpretability_method": "LIME",
    "step": 181,
    "transaction_type": "Transfer",
    "amount": 2500,
    "oldbalanceOrg": 5000,
    "newbalanceOrig": 2500
}

resp = requests.post(url, json=payload, timeout=60)
resp.raise_for_status()
data = resp.json()

print("Prediction:", data["prediction_text"])
print("Explanation:", data["model_explanation"][:300], "...")
```

##### Example JavaScript (fetch)
```js
const url = "https://fraudxai-sense-15ee3d1f35e7.herokuapp.com/predict_and_explain";

const payload = {
  selected_model: "Random Forest",
  selected_interpretability_method: "LIME",
  step: 181,
  transaction_type: "Transfer",
  amount: 2500,
  oldbalanceOrg: 5000,
  newbalanceOrig: 2500
};

const resp = await fetch(url, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(payload)
});

if (!resp.ok) throw new Error(await resp.text());
const data = await resp.json();

console.log("Prediction:", data.prediction_text);
console.log("Explanation:", data.model_explanation);
```

##### Response fields (high-level)
- `prediction_text`: human-readable outcome
- `model_explanation`: explanation narrative (LIME/SHAP)
- `mod_plot`: Plotly JSON for local explanation plot
- `features_influence`: per-feature influence summary
- `network_graph`: Plotly JSON for interaction network
- `top_main_effect`, `top_interaction`: key drivers + interaction pairs
- `radial_plot`, `bar_chart`: Plotly JSON counterfactual visualisations
- `narrative`: counterfactual narrative guidance
- `explanation_metadata`: explained class/scale, fraud probability, signed
  attributions, absolute magnitude shares, and feature-direction counts; SHAP
  includes its baseline and additivity residual, while LIME includes surrogate
  fidelity and its local estimate
- `interaction_metadata`: local interaction method, output scale, baseline,
  main effects, and unique signed pairs, or an availability status
- `counterfactual`: validated raw/engineered records, original/alternative model
  labels and probabilities, enforced constraints, and search status

### Explanation semantics

Local SHAP explains `predict_proba` for fraud label `1`, selected from the model's
actual class order. Values are additive contributions in probability units:
baseline probability + signed attributions approximately equals the model's
fraud probability. These are model probabilities; calibration is not established
by this explanation. A single cached calculation supplies the chart, narrative,
and structured metadata.

Influence shares use `abs(attribution) / sum(abs(attributions)) * 100`, with the
sign reported separately. They are relative magnitudes, not percentage-point
changes in fraud probability. Direction percentages count positive, negative,
and near-zero contributions over the same complete feature set. All-zero
attributions have zero magnitude shares; no division by zero is performed.
LIME explains the same fraud output and reports surrogate fidelity because its
local approximation can disagree with the classifier.

For Random Forest and Gradient Boost SHAP requests, API interaction graphs use
SHAP Exact's probability-scale Shapley-Taylor order-two decomposition over a
deterministic reference sample. Main effects are the diagonal; each unique pair
is the sum of its two symmetric off-diagonal entries. Pairs are ranked by
absolute magnitude with their sign preserved. Graphs omit self-loops, and edge
colors distinguish positive and negative contributions. The legacy research
`ModelExplainer` constructor without reference data retains Tree SHAP and
explicitly labels Gradient Boost interaction values as log-odds.

Counterfactual search varies only raw amount and observed balances. Time and the
encoded outgoing transaction type remain fixed. Every candidate is checked for
positive amount, nonnegative balances, ending balance no higher than starting
balance, finite model inputs, and reference-derived search ranges. The debit
cannot exceed the amount, allowing one cent plus 1e-8 for rounding as observed in
the stored data. Balance-change, zero-balance, and ratio features are recomputed
before every model evaluation; the final alternative must independently reverse
the model's predicted class. The original observed balances are retained for
comparison. Queries outside the counterfactual feasibility rules keep their
prediction and report counterfactual search as unavailable.

The search is seeded and bounded, with independent random streams for continuous
fields. Legacy procedural and notebook counterfactual helpers use the same
constrained implementation. Status is `found`, `not_found` (including a
completed search with no valid alternative), or `unavailable` (search failure).
When no alternative is available, the original prediction and local explanation
are returned and counterfactual plot values serialize to JSON `null`. A result
does not guarantee minimum changes, causal effects, actionability, or a
real-world outcome. Radar axes are independently normalized for comparison,
with raw values retained in hover text.

### Local setup and tests

Use Python 3.11 for the pinned model/runtime dependencies. Create and activate a
virtual environment, then run:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python app.py
```

The models are loaded from `model/` and the reference CSV from
`data/fraud_data.csv`, relative to the source files rather than the shell's
working directory. Startup fails if required resources are missing, cannot be
loaded, or disagree with the expected feature schema. The production entry point
is `gunicorn wsgi:app`; importing `app` alone does not load the models.

The test suite covers feature parity with stored training rows, validation before
inference, HTTP errors, model routing, resource/schema failures, probability-targeted
attribution, influence semantics, unique interaction pairs, valid constrained
counterfactuals, and real SHAP/LIME/DiCE HTTP flows. Integration
tests additionally load the real pipelines and reference data. For a lightweight
run without integration tests, use `python -m pytest -q -m "not integration"`.

### Reproducible training and evaluation

The maintained training entry point starts from the complete engineered CSV:

```bash
python -m pip install -r requirements-training.lock.txt
python train.py --data data/fraud_data.csv --folds 5 --seed 42 --output evaluation/repeat-seed42
```

This trains the three predefined serving architectures (RF + ADASYN, Gradient
Boost + BorderlineSMOTE, and MLP + SMOTETomek). Each fold fits a fresh
`StandardScaler → sampler → classifier` imbalanced-learn pipeline. Validation
and holdout rows are never resampled or used to fit the scaler. Hyperparameters
and the default prediction rule are fixed before inspecting the holdout.

Exact equality across all eight features defines duplicate groups; conflicting
labels within a group are rejected. Stratification operates on unique groups,
then expands them back to original rows, retaining their multiplicities. Every
group remains entirely in training or holdout, and entirely in one validation
fold. The 20% holdout setting refers to groups, so the row fraction can differ
slightly. For the supplied dataset and seed 42, training contains 159,955 rows
and the untouched holdout 40,045 rows, with zero duplicate-feature overlap.

Splits, fold shuffling, all samplers, and every classifier (including MLP) use
explicit seeds. Fits use one numerical thread and fresh estimator clones.
Reports record source/data/artifact hashes, package versions, configuration,
fold isolation audits, training warnings, original-row split assignments, and
per-row holdout predictions. Metrics include fraud precision, recall, F1, ROC
AUC, average precision, balanced accuracy, and confusion matrices. Separate
unique-vector holdout metrics show the effect of duplicate multiplicities.
Reproduction depends on the same ordered input, source, software environment,
seed, and thread settings; the environment is recorded for comparison.
The training lock file pins the numerical runtime and its transitive dependencies
to the versions used in this evaluation; the JSON report records the wider
application environment as well.

Results and fitted pipelines are written only to the requested empty output
directory. Existing results are preserved; choose a new directory for a rerun.
The `model/` serving weights are not promoted or replaced by this command.
The completed full-data comparison is recorded in
[`evaluation/grouped-seed42/summary.md`](evaluation/grouped-seed42/summary.md),
with full evidence in its JSON report. That comparison runs per-model jobs in
separate child directories and combines them with:

```bash
python summarize_evaluation.py evaluation/grouped-seed42
```

The combiner checks that datasets, splits, source revisions, environments, and
evaluation protocols agree before producing a comparison and source archive.
The root `model training.ipynb` and its checkpoint compare nine model/sampler
candidates on identical grouped training folds, select by cross-validation
average precision, and evaluate the selected candidate once on the holdout.
Obsolete notebook outputs have been cleared; historical scores remain in Git
history and use a different protocol. This exploratory notebook uses ten folds;
the recorded three-configuration comparison above uses five fixed folds.
Both workflows use grouped original rows and in-fold sampling.
`split_fraud_data` provides the shared, unresampled grouped split for comparing
multiple sampling strategies on identical folds.
The legacy `split_and_sample_data` name now emits a deprecation warning and
returns **unresampled** rows; pass its strategy explicitly to
`create_pipeline(model, sampling_technique=...)`.

Serving explanation references now use copies of the original grouped training
partition. Startup no longer performs resampling. This changes the SHAP
reference distribution while retaining the existing serving-model weights.
These checks prevent identical-vector leakage; temporal, account-based, and
external validation still require information not present in this CSV.
