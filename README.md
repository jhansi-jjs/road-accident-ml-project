# Road Accident Severity Prediction: Ordinal Modeling, Cost-Sensitive Imbalance Audit, Calibrated Uncertainty & TreeSHAP

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.8.0-orange.svg)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-0.51.0-green.svg)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Research Scope:** This repository upgrades standard multiclass UK road accident severity classifiers into an ordinal, leakage-audited decision-support and empirical benchmarking pipeline combining: **Frank & Hall (2001) ordinal decomposition**, **asymmetric distance-weighted cost matrices**, **Platt probability calibration & marginal split conformal sets**, and **exact TreeSHAP local explanations**.
>
> **Empirical Integrity Notice:** All reported metrics in this README and `paper/draft_outline.md` come strictly from verified experimental runs on real UK Department for Transport (DfT) STATS19 records (`data/UK_Accident.csv`, `strict_dispatch_only=True`, post-accident leakage features excluded). No synthetic data feeds any reported metric.

---

## Executive Summary & Baseline Collapse Audit

Many studies evaluating the 1,504,150-record UK DfT STATS19 dataset report **~85% accuracy** using standard multiclass classifiers. However, the class distribution is heavily skewed toward minor collisions:
- **Class 3 (Slight / Low):** 1,280,205 incidents (**85.11%**)
- **Class 2 (Serious / Medium):** 204,504 incidents (**13.60%**)
- **Class 1 (Fatal / High):** 19,441 incidents (**1.29%**)

A trivial **Majority-Class Dummy Predictor** predicting only Class 3 (Slight) achieves **85.10%–85.11% accuracy** with **0.00% Fatal Recall**. Under strict prediction-time feature filtering (excluding post-crash outcomes `Number_of_Casualties` and `Did_Police_Officer_Attend_Scene_of_Accident`), standard multiclass Logistic Regression achieves **85.08% accuracy** and **0.00% Fatal Recall** (`QWK = -0.0007`), statistically indistinguishable from the dummy predictor under the Stuart-Maxwell test ($\chi^2 = 1.0, p = 0.6065$).

---

## Dataset Acquisition & Preparation Setup

`data/UK_Accident.csv` (~449 MB) and `outputs/cleaned_dataset.csv` (~368 MB) are excluded from git via `.gitignore`. To reproduce experiments:

1. **Source & License (Verified):**
   - **Kaggle Dataset:** *Road Accident (United Kingdom (UK)) Dataset* (`devansodariya/road-accident-united-kingdom-uk-dataset`, https://www.kaggle.com/datasets/devansodariya/road-accident-united-kingdom-uk-dataset)
   - **Upstream Origin & License:** UK Department for Transport (DfT) **STATS19 Road Safety Data** (2005–2014 excluding 2008; 1,504,150 records), licensed under the **UK Open Government Licence (OGL) v3.0**.
2. **Download & Prepare:**
   ```bash
   kaggle datasets download -d devansodariya/road-accident-united-kingdom-uk-dataset -p data --unzip
   python -m src.preprocessing.clean --prepare
   ```
   This builds `outputs/cleaned_dataset.csv`. When `load_clean_data(strict_dispatch_only=True)` runs (default across all pipelines), post-crash leakage variables (`Number_of_Casualties`, `Did_Police_Officer_Attend_Scene_of_Accident`) are automatically removed, yielding **43 prediction-time features** (after one-hot encoding in `src/preprocessing/encode.py`). See [docs/dataset_setup.md](docs/dataset_setup.md) and [docs/feature_justification.md](docs/feature_justification.md).
3. **Smoke Testing Only (Non-Reportable):**
   ```bash
   python -m src.preprocessing.clean --smoke-test
   ```
   Writes a synthetic fixture solely to `outputs/smoke_test_dataset.csv` (**SMOKE TEST ONLY — NOT FOR REPORTED RESULTS**).

---

## Experimental Results (Labeled by Evaluation Protocol)

> Each table below specifies its exact evaluation split and sample size. Cross-validation benchmarks, single-split ablations, and the full 40k pipeline run are kept strictly separate.

### 1. Baseline Collapse Verification (`results/metrics/baseline_collapse_proof.csv`)
**Evaluation Protocol:** Single stratified 60/20/20 split (`sample_n=25,000` -> 15,000 train / 5,000 calibration / 5,000 held-out test, `seed=42`, 43 leakage-free features).

| Model | Accuracy (%) | Macro-F1 | QWK | Ordinal MAE | Fatal Recall (Class 1) | Serious Recall (Class 2) | Slight Recall (Class 3) | Total Cost | Stuart-Maxwell vs Dummy / LR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Majority Class Predictor (Dummy) | 85.10 | 0.3065 | 0.0000 | 0.1620 | 0.00% | 0.00% | 100.00% | 2660.0 | *Reference* |
| Stratified Random Baseline | 73.42 | 0.3308 | 0.0005 | 0.2862 | 3.08% | 11.76% | 84.35% | 3087.0 | — |
| Standard Multiclass Logistic Reg. | 85.08 | 0.3065 | -0.0007 | 0.1624 | 0.00% | 0.00% | 99.98% | 2664.0 | vs Dummy: $p = 0.6065$ |
| Ordinal RF (`balanced`) + Cost Matrix ($p=2, w_1=5$) | 26.80 | 0.2038 | 0.0493 | 0.7810 | 20.00% | 75.88% | 19.06% | 4779.0 | vs LR: $p < 10^{-15}$ |

*Trade-off Note:* Without post-crash casualty leakage, pushing Fatal Recall to **20.00%** via unbalanced cost penalties causes accuracy to drop to **26.80%** and Ordinal MAE to rise to **0.7810** (because most collisions are Slight but get escalated to Serious/Fatal).

---

### 2. Stratified 5-Fold Cross-Validation Benchmark (`results/metrics/benchmark_comparison.csv`)
**Evaluation Protocol:** Stratified 5-Fold CV (`sample_n=20,000`, 5 folds preserving 1.29% Fatal ratio, 4,000 validation rows per fold, `seed=42`, 43 leakage-free features; standard `predict()` without cost-matrix decoding or Platt scaling). Metrics reported as **mean ± std** across 5 folds.

| Model | Accuracy (mean ± std) | Macro-F1 (mean ± std) | QWK (mean ± std) | Ordinal MAE (mean ± std) | Fatal Recall (mean ± std) | ECE (mean ± std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Class Baseline | 85.11 ± 0.01% | 0.3065 ± 0.0000 | 0.0000 ± 0.0000 | 0.1619 ± 0.0002 | 0.00 ± 0.00% | 0.1489 ± 0.0001 |
| Random Stratified Baseline | 73.95 ± 0.33% | 0.3355 ± 0.0072 | 0.0012 ± 0.0134 | 0.2829 ± 0.0034 | 1.55 ± 2.13% | 0.0001 ± 0.0000 |
| Logistic Regression (Multiclass) | 85.11 ± 0.01% | 0.3065 ± 0.0000 | 0.0000 ± 0.0000 | 0.1619 ± 0.0002 | 0.00 ± 0.00% | 0.0083 ± 0.0041 |
| Decision Tree (Multiclass) | 82.53 ± 0.64% | 0.3269 ± 0.0037 | 0.0283 ± 0.0073 | 0.1877 ± 0.0061 | 0.00 ± 0.00% | 0.0545 ± 0.0018 |
| Random Forest (Multiclass) | 85.11 ± 0.01% | 0.3065 ± 0.0000 | 0.0009 ± 0.0022 | 0.1618 ± 0.0001 | 0.00 ± 0.00% | 0.0146 ± 0.0034 |
| Support Vector Machine (Multiclass) | 85.11 ± 0.01% | 0.3065 ± 0.0000 | 0.0000 ± 0.0000 | 0.1619 ± 0.0002 | 0.00 ± 0.00% | 0.0077 ± 0.0033 |
| Ordinal Logistic Regression (`mord`) | 85.11 ± 0.01% | 0.3065 ± 0.0000 | 0.0000 ± 0.0000 | 0.1619 ± 0.0002 | 0.00 ± 0.00% | 0.0117 ± 0.0012 |
| **Ordinal Random Forest (Frank & Hall 2001)** | **80.82 ± 0.29%** | **0.3463 ± 0.0050** | **0.1023 ± 0.0172** | **0.2298 ± 0.0040** | **11.19 ± 2.48%** | **0.1565 ± 0.0072** |
| CORN Ordinal Tabular MLP | 85.11 ± 0.01% | 0.3065 ± 0.0000 | 0.0000 ± 0.0000 | 0.1619 ± 0.0002 | 0.00 ± 0.00% | 0.0184 ± 0.0065 |

*Finding:* Under balanced class weights without post-hoc recalibration, `OrdinalRandomForest` is the only evaluated model with non-zero 5-fold Fatal Recall (**11.19 ± 2.48%**) and highest Macro-F1 (**0.3463**) and QWK (**0.1023**), at the expense of higher uncalibrated ECE (**0.1565**).

---

### 3. Systematic 4-Tier Ablation Study (`results/metrics/ablation_study.csv`)
**Evaluation Protocol:** Single stratified 60/20/20 split (`sample_n=25,000` -> 15,000 train / 5,000 calibration / 5,000 held-out test, `seed=42`, 43 leakage-free features).

| Tier | Pipeline Configuration | Accuracy (%) | Macro-F1 | QWK | Ordinal MAE | Fatal Recall (%) | ECE | Conformal Coverage Overall | Conformal Coverage Fatal | Avg Set Size |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Multiclass Baseline (Standard RF, unweighted) | 85.10 | 0.3085 | 0.0068 | 0.1618 | 0.0 | 0.0157 | N/A | N/A | N/A |
| **2** | + Ordinal Modeling (Frank & Hall 2001, unweighted) | 85.08 | 0.3075 | 0.0050 | 0.1620 | 0.0 | 0.0141 | N/A | N/A | N/A |
| **3** | + Ordinal (`balanced`) + Imbalance Cost Matrix | **26.80** | **0.2038** | **0.0493** | **0.7810** | **20.0** | **0.1600** | N/A | N/A | N/A |
| **4** | Full Pipeline (+ Platt Calibration & Conformal Sets) | **80.14** | **0.3654** | **0.1136** | **0.2084** | **0.0** | **0.0114** | **90.58%** | **0.0%** | **1.274** |

*Critical Finding on Calibration vs. Recall Trade-off:*
- Adding the cost matrix on top of `class_weight="balanced"` (Tier 3) achieves **20.0% Fatal Recall**, but incurs a sharp drop in Accuracy (**26.80%**) and rise in Ordinal MAE (**0.7810**) with poor probability calibration (**ECE = 0.1600**).
- Applying Platt scaling on the calibration split (Tier 4) reduces ECE from **0.1600 to 0.0114** and raises QWK to **0.1136** / Macro-F1 to **0.3654**, **but reverts Fatal Recall to 0.0%** because calibrated probabilities re-anchor near the 1.29% empirical Fatal prior, keeping $P_{\text{cal}}(Y=1\mid x)$ below the fixed MEC threshold ($P(Y=1\mid x) > 0.40$ required against Slight/Serious penalties). Calibration is therefore an accuracy/probability-reliability step rather than an unqualified win for rare fatal detection.

---

### 4. Production Artifact Pipeline & Uncertainty Audit (`train_full_system.py`)
**Evaluation Protocol:** Single stratified 60/20/20 split (`sample_n=40,000` -> 24,000 train / 8,000 calibration / 8,000 held-out test, `seed=42`, 43 leakage-free features).
- **Point Metrics (`results/experiment_log.csv`):** Accuracy `80.55%`, Macro-F1 `0.3577`, QWK `0.1020`, Ordinal MAE `0.2041`, **Fatal Recall `0.00%`**, Serious Recall `15.09%`, Slight Recall `92.23%`, ECE `0.0069`.
- **Split Conformal Evaluation (`results/metrics/conformal_coverage_summary.json`, $\alpha=0.10$):**
  - Overall marginal coverage: **89.89%** (avg set size **1.23 classes**; targets ~90% overall marginal validity, **not** class-conditional).
  - **Per-Class Empirical Coverage:** Fatal (Class 1, $n=104$): **0.00%** | Serious (Class 2, $n=1,087$): **35.14%** | Slight (Class 3, $n=6,809$): **100.00%**.
  - Because global split conformal uses one quantile ($\hat{q}=0.8287$), minority classes whose calibrated probabilities lie below $1 - \hat{q} = 0.1713$ are systematically omitted. Future deployment for safety-critical triage requires class-conditional (Mondrian) conformal quantiles.
- **Exact TreeSHAP Verification (`src/explainability/shap_analysis.py` & `app.py`):**
  - Unwraps `PostHocCalibrator` and explains **both** Frank & Hall underlying tree classifiers separately:
    - Threshold 0 (`classifiers_[0]`, label 0): $P_{\text{uncal}}(Y = \text{Fatal} \mid x)$ — batch max additivity error $9.39 \times 10^{-15}$.
    - Threshold 1 (`classifiers_[1]`, label 0): $P_{\text{uncal}}(Y \le \text{Serious} \mid x)$ — batch max additivity error $2.16 \times 10^{-15}$.
  - Measured `app.py` inference telemetry: `TreeExplainer` prewarm takes **0.1468s** at startup; verified live `/api/predict` dual-threshold SHAP latency is **530.23ms** with additivity error $< 10^{-14}$.

---

## Quickstart & Reproduction

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Download UK_Accident.csv from Kaggle into data/ and prepare outputs/cleaned_dataset.csv
python -m src.preprocessing.clean --prepare

# 3. Run leakage-free evaluation suites
python -m src.evaluation.investigate_baseline_collapse
python -m src.evaluation.ablation_runner
python -m src.evaluation.cross_validation

# 4. Train serialized models + generate figures & hotspot map
python -m src.train_full_system

# 5. Launch web app (returns HTTP 503 if artifacts are missing; no preset fallback predictions)
python app.py
```

---

## Contributors
- **Jhansi Lakshmi** — Project Lead & Implementation
- Machine Learning & Intelligent Transportation Systems Research Group
