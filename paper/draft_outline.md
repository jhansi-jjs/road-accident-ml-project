# Ordinal, Imbalance-Aware, and Explainable Road Accident Severity Prediction with Calibrated Uncertainty

**Authors:** Jhansi et al.  
**Affiliation:** Machine Learning & Intelligent Transportation Systems Research  
**Target Venue:** *Accident Analysis & Prevention* / *IEEE Transactions on Intelligent Transportation Systems* / *Transportation Research Part C: Emerging Technologies*

---

## Abstract
Accident severity prediction supports emergency medical services (EMS) dispatch, infrastructure safety audits, and traffic risk prioritization. Yet prior studies on the 1,504,150-record UK Department for Transport (DfT) STATS19 dataset predominantly model severity as unordered multiclass classification evaluated via raw accuracy (~85%) and often retain post-accident leakage features (such as casualty counts and police attendance). In this study, we enforce strict prediction-time feature availability (excluding post-crash outcomes, leaving 43 infrastructure, temporal, environmental, and vehicle-count predictors) and prove that conventional multiclass baselines suffer from **majority-class collapse**: because 85.11% of crashes are "Slight," unweighted multiclass Logistic Regression achieves 85.08% accuracy with 0.00% Fatal recall (`QWK = -0.0007`), statistically indistinguishable from a trivial dummy majority predictor (Stuart-Maxwell $\chi^2 = 1.0, p = 0.6065$).

We systematically evaluate an ordinal-aware pipeline integrating: (1) Frank & Hall (2001) binary decomposition (`OrdinalRandomForest`), proportional-odds logistic regression, and CORN ordinal deep tabular networks; (2) an asymmetric quadratic ordinal cost matrix ($C_{i,j} = |i - j|^p \cdot w_i$) decoded via Bayes Minimum Expected Cost (MEC); and (3) disjoint 20% calibration-split Platt scaling, Split Conformal Prediction ($\alpha=0.10$), and dual-threshold TreeSHAP explanations. Our empirical audit reveals both clear benefits and fundamental rare-class trade-offs: in 5-fold stratified cross-validation ($n=20{,}000$), balanced `OrdinalRandomForest` achieves the highest Macro-F1 ($0.3463 \pm 0.0050$), QWK ($0.1023 \pm 0.0172$), and Fatal Recall ($11.19 \pm 2.48\%$) compared to $0.00\%$ for all classical and neural baselines. In a separate single 60/20/20 ablation split ($n=25{,}000$), adding unbalanced cost-sensitive MEC raises Fatal Recall to $20.00\%$, but causes Accuracy to fall to $26.80\%$ and Ordinal MAE to rise to $0.7810$ ($\text{ECE} = 0.1600$). Post-hoc Platt calibration reduces ECE to $0.0114$ ($0.0069$ in the $n=40{,}000$ production split) and raises QWK to $0.1136$ and Macro-F1 to $0.3654$, but re-anchoring probabilities to the $1.29\%$ Fatal prior reduces Fatal Recall back to $0.00\%$ under fixed MEC thresholds. Similarly, marginal split conformal prediction meets its ~90% overall coverage target ($90.58\%$ at $n=25{,}000$; $89.89\%$ at $n=40{,}000$, average set size $1.23$ classes), while covering $100.00\%$ of Slight cases, $35.14\%$ of Serious cases, and $0.00\%$ of Fatal cases—demonstrating why class-conditional (Mondrian) conformal calibration is essential for rare fatal events.

---

## 1. Introduction

Traffic collisions represent a leading cause of morbidity and economic loss. Over the past decade, numerous studies have trained classical classifiers (Logistic Regression, Decision Trees, Random Forests, SVMs) on the UK DfT STATS19 dataset (2005–2014 excluding 2008, 1,504,150 records; Kaggle mirror `devansodariya/road-accident-united-kingdom-uk-dataset`, UK Open Government Licence v3.0).

### 1.1 The Baseline Collapse Hypothesis
In the UK DfT dataset, severity is severely imbalanced:
- **Class 3 (Slight):** 1,280,205 incidents (**85.11%**)
- **Class 2 (Serious):** 204,504 incidents (**13.60%**)
- **Class 1 (Fatal):** 19,441 incidents (**1.29%**)

A naive majority-class dummy predictor assigning every collision to Class 3 achieves **85.10%–85.11% accuracy** while missing **100% of Fatal and Serious crashes**. As confirmed in Section 4, standard multiclass Logistic Regression, unweighted Random Forest, and LinearSVC collapse onto this majority regime when evaluated with strict prediction-time features.

### 1.2 Ordinal Geometry & Methodological Contributions
Road accident severity is strictly ordered:
$$\text{Fatal } (1) \succ \text{Serious } (2) \succ \text{Slight } (3)$$
Our framework contributes:
1. **Strict Prediction-Time Leakage Exclusion:** Excluding downstream outcome variables (`Number_of_Casualties`, `Did_Police_Officer_Attend_Scene_of_Accident`) to retain only 43 pre-crash and initial-dispatch variables.
2. **Ordinal Modeling Comparison:** Benchmarking cumulative proportional-odds regression, Frank & Hall (2001) binary decomposition (`OrdinalRandomForest`), and CORN deep tabular networks against classical baselines.
3. **Asymmetric Cost Matrix & Calibration Audit:** Exposing the exact empirical trade-off between rare-class sensitivity (Cost-Matrix MEC), probability reliability (Platt ECE), and marginal vs. class-conditional Split Conformal coverage.
4. **Threshold-Exact TreeSHAP:** Unwrapping `PostHocCalibrator` to explain both underlying Frank & Hall threshold probabilities with verified machine-precision additivity ($\text{err} < 10^{-14}$).

---

## 2. Methodological Framework

### 2.1 Dataset & Label-Leakage Audit
From the 33 raw columns in `UK_Accident.csv`, non-predictive identifiers and ultra-sparse fields (`Accident_Index`, `LSOA_of_Accident_Location`, `Special_Conditions_at_Site`, `Carriageway_Hazards`, coordinates, local authority codes, raw date/time strings) are removed. Post-crash outcome attributes are strictly excluded:
- `Number_of_Casualties`: Known only after EMS medical triage; mechanically entangled with Fatal definitions.
- `Did_Police_Officer_Attend_Scene_of_Accident`: Operational response mandated after serious/fatal collisions.
All remaining 43 encoded features represent static roadway attributes, ambient weather/lighting/surface conditions, jurisdiction, temporal trend (`Year`, `Day_of_Week`), and initial `Number_of_Vehicles`. Data are split strictly **60% Train / 20% Calibration / 20% Held-Out Test** (stratified on severity), with `StandardScaler` fit solely on the training split.

### 2.2 Ordinal Formulations
- **Proportional-Odds Cumulative Logit (`mord.LogisticIT`):** $\ln \frac{P(Y \le k \mid \mathbf{x})}{P(Y > k \mid \mathbf{x})} = \alpha_k - \boldsymbol{\beta}^T \mathbf{x}$, $k \in \{1, 2\}$.
- **Frank & Hall (2001) Ordinal Random Forest:** Trains $K-1 = 2$ binary Random Forests ($C_0$ on $Y > 1$; $C_1$ on $Y > 2$). Enforcing monotonicity $P(Y > 2) \le P(Y > 1)$:
  $$P(Y = 1) = 1 - P(Y > 1), \quad P(Y = 2) = P(Y > 1) - P(Y > 2), \quad P(Y = 3) = P(Y > 2)$$
- **CORN Deep Tabular MLP (`coral_pytorch`):** Conditional ordinal regression over rank thresholds trained with Adam.

### 2.3 Asymmetric Cost Matrix & Calibration / Conformal Pipeline
Misclassification costs follow $C_{i,j} = |i - j|^p \cdot w_i$ with $p = 2.0$ and $w = \{1: 5.0, 2: 2.0, 3: 1.0\}$, decoded via Bayes Minimum Expected Cost:
$$\hat{y} = \arg\min_{j \in \{1, 2, 3\}} \sum_{i=1}^3 \hat{P}(Y = i \mid \mathbf{x}) C_{i, j}$$
Platt scaling (multinomial logistic regression on logit-transformed probabilities) and Split Conformal Prediction ($s_i = 1 - \hat{P}(Y = y_i \mid \mathbf{x}_i)$, $\alpha = 0.10$) are fitted exclusively on the disjoint 20% calibration split. Note that split conformal achieves finite-sample **marginal** validity $P(Y_{\text{new}} \in C(\mathbf{X}_{\text{new}})) \ge 1 - \alpha$ overall across the test distribution, **not** conditional coverage per severity class.

---

## 3. Experimental Results (Verified Against Saved CSVs)

### 3.1 Verification of Baseline Collapse (Table 1)
*Evaluation Protocol:* Single stratified 60/20/20 split (`sample_n=25,000` $\rightarrow$ 15,000 train / 5,000 cal / 5,000 held-out test, `seed=42`, 43 leakage-free features; `results/metrics/baseline_collapse_proof.csv`).

| Model | Accuracy (%) | Macro-F1 | QWK | Ordinal MAE | Fatal Recall (%) | Serious Recall (%) | Slight Recall (%) | Total Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Class Predictor (Dummy) | 85.10 | 0.3065 | 0.0000 | 0.1620 | 0.00 | 0.00 | 100.00 | 2660.0 |
| Stratified Random Baseline | 73.42 | 0.3308 | 0.0005 | 0.2862 | 3.08 | 11.76 | 84.35 | 3087.0 |
| Standard Multiclass Logistic Reg. | 85.08 | 0.3065 | -0.0007 | 0.1624 | 0.00 | 0.00 | 99.98 | 2664.0 |
| Ordinal RF (`balanced`) + Cost Matrix | 26.80 | 0.2038 | 0.0493 | 0.7810 | 20.00 | 75.88 | 19.06 | 4779.0 |

*Statistical Significance (`results/metrics/significance_tests.json`):*
- **Logistic Regression vs. Majority Dummy:** Stuart-Maxwell $\chi^2 = 1.0, \text{df}=2, p = 0.6065$ (not significant); Paired Bootstrap $\Delta\text{QWK} = -0.0007$ (95% CI $[-0.0027, 0.0000], p = 0.788$). Confirms Logistic Regression collapses to the majority regime.
- **Ordinal RF + Cost Matrix vs. Logistic Regression:** Stuart-Maxwell $\chi^2 = 4105.00, \text{df}=2, p < 10^{-15}$; Paired Bootstrap $\Delta\text{QWK} = +0.0499$ (95% CI $[+0.0388, +0.0623], p < 0.001$). Raising Fatal Recall to $20.00\%$ comes at the cost of $26.80\%$ accuracy and $0.7810$ Ordinal MAE ($\Delta\text{MAE} = +0.6191$).

### 3.2 Stratified 5-Fold Cross-Validation Benchmark (Table 2)
*Evaluation Protocol:* Stratified 5-Fold CV (`sample_n=20,000`, 4,000 validation rows per fold preserving 1.29% Fatal class, `seed=42`, 43 leakage-free features; standard `predict()` without cost-matrix decoding or Platt calibration; `results/metrics/benchmark_comparison.csv`).

| Model | Accuracy (mean ± std) | Macro-F1 (mean ± std) | QWK (mean ± std) | Ordinal MAE (mean ± std) | Fatal Recall (mean ± std) | ECE (mean ± std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Class Baseline | 85.11 ± 0.01% | 0.3065 ± 0.0000 | 0.0000 ± 0.0000 | 0.1619 ± 0.0002 | 0.00 ± 0.00% | 0.1489 ± 0.0001 |
| Random Stratified Baseline | 73.95 ± 0.33% | 0.3355 ± 0.0072 | 0.0012 ± 0.0134 | 0.2829 ± 0.0034 | 1.55 ± 2.13% | 0.0001 ± 0.0000 |
| Logistic Regression (Multiclass) | 85.11 ± 0.01% | 0.3065 ± 0.0000 | 0.0000 ± 0.0000 | 0.1619 ± 0.0002 | 0.00 ± 0.00% | 0.0083 ± 0.0041 |
| Decision Tree (Multiclass) | 82.53 ± 0.64% | 0.3269 ± 0.0037 | 0.0283 ± 0.0073 | 0.1877 ± 0.0061 | 0.00 ± 0.00% | 0.0545 ± 0.0018 |
| Random Forest (Multiclass) | 85.11 ± 0.01% | 0.3065 ± 0.0000 | 0.0009 ± 0.0022 | 0.1618 ± 0.0001 | 0.00 ± 0.00% | 0.0146 ± 0.0034 |
| Support Vector Machine (Multiclass) | 85.11 ± 0.01% | 0.3065 ± 0.0000 | 0.0000 ± 0.0000 | 0.1619 ± 0.0002 | 0.00 ± 0.00% | 0.0077 ± 0.0033 |
| Ordinal Logistic Regression (`mord`) | 85.11 ± 0.01% | 0.3065 ± 0.0000 | 0.0000 ± 0.0000 | 0.1619 ± 0.0002 | 0.00 ± 0.00% | 0.0117 ± 0.0012 |
| **Ordinal Random Forest (Frank & Hall)** | **80.82 ± 0.29%** | **0.3463 ± 0.0050** | **0.1023 ± 0.0172** | **0.2298 ± 0.0040** | **11.19 ± 2.48%** | **0.1565 ± 0.0072** |
| CORN Ordinal Tabular MLP | 85.11 ± 0.01% | 0.3065 ± 0.0000 | 0.0000 ± 0.0000 | 0.1619 ± 0.0002 | 0.00 ± 0.00% | 0.0184 ± 0.0065 |

### 3.3 Systematic 4-Tier Ablation Study (Table 3)
*Evaluation Protocol:* Single stratified 60/20/20 split (`sample_n=25,000` $\rightarrow$ 15,000 train / 5,000 cal / 5,000 held-out test, `seed=42`, 43 leakage-free features; `results/metrics/ablation_study.csv`).

| Tier | Configuration | Accuracy (%) | Macro-F1 | QWK | Ordinal MAE | Fatal Recall (%) | ECE | Conformal Overall Cov. | Conformal Fatal Cov. | Avg Set Size |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Multiclass RF (Unweighted) | 85.10 | 0.3085 | 0.0068 | 0.1618 | 0.0 | 0.0157 | N/A | N/A | N/A |
| 2 | + Ordinal RF (Unweighted) | 85.08 | 0.3075 | 0.0050 | 0.1620 | 0.0 | 0.0141 | N/A | N/A | N/A |
| 3 | + Ordinal (`balanced`) + Cost Matrix | 26.80 | 0.2038 | 0.0493 | 0.7810 | 20.0 | 0.1600 | N/A | N/A | N/A |
| 4 | Full Pipeline (+ Platt + Conformal) | 80.14 | 0.3654 | 0.1136 | 0.2084 | 0.0 | 0.0114 | 90.58% | 0.0% | 1.274 |

*Critical Calibration & Conformal Finding:* Post-hoc Platt scaling reduces ECE from `0.1600` (Tier 3) to `0.0114` (Tier 4), elevating QWK to `0.1136` and Macro-F1 to `0.3654`. However, re-anchoring output probabilities to the empirical 1.29% Fatal prior drives calibrated $P_{\text{cal}}(Y=1\mid \mathbf{x})$ below the fixed MEC cutoff ($P(Y=1\mid \mathbf{x}) > 0.40$ under $p=2, w_1=5$), eliminating the Tier 3 Fatal Recall gain (reverting from $20.0\%$ back to $0.0\%$). This proves post-hoc calibration is not an unalloyed win for minority sensitivity when paired with unadjusted MEC costs.

### 3.4 Production Pipeline & Per-Class Conformal Coverage (Table 4)
*Evaluation Protocol:* Single stratified 60/20/20 split (`sample_n=40,000` $\rightarrow$ 24,000 train / 8,000 cal / 8,000 held-out test, `seed=42`, 43 leakage-free features; `results/experiment_log.csv` & `results/metrics/conformal_coverage_summary.json`).
- **Point Metrics:** Accuracy **80.55%**, Macro-F1 **0.3577**, QWK **0.1020**, Ordinal MAE **0.2041**, Fatal Recall **0.00%**, Serious Recall **15.09%**, Slight Recall **92.23%**, ECE **0.0069**.
- **Conformal Coverage ($\alpha = 0.10$, quantile $\hat{q} = 0.8287$):**
  - **Overall Marginal Coverage:** **89.89%** (avg set size **1.23 classes**).
  - **Class 1 (Fatal, $n=104$):** **0.00%** empirical coverage.
  - **Class 2 (Serious, $n=1,087$):** **35.14%** empirical coverage.
  - **Class 3 (Slight, $n=6,809$):** **100.00%** empirical coverage.
  Because marginal split conformal applies a single threshold $P(Y=c\mid x) \ge 1 - \hat{q} = 0.1713$, the 85.11% Slight class absorbs the coverage budget while the 1.29% Fatal class receives 0% empirical coverage.

---

## 4. Explainability: Dual-Threshold TreeSHAP Audit
Unwrapping `PostHocCalibrator`, `TreeExplainer` is evaluated directly on both underlying Random Forest binary thresholds (`n=200` test subsample; `results/metrics/feature_attribution_summary.json`):
- **Threshold 0 (`classifiers_[0]`, label 0) — $P_{\text{uncal}}(Y = \text{Fatal} \mid \mathbf{x})$:**
  - Verified TreeSHAP additivity max error: **$9.388 \times 10^{-15}$**.
  - Top global drivers (mean $|\phi_j|$): `Speed_limit` (0.0750), `Police_Force` (0.0564), `Year` (0.0460), `Number_of_Vehicles` (0.0402), `Day_of_Week` (0.0396).
- **Threshold 1 (`classifiers_[1]`, label 0) — $P_{\text{uncal}}(Y \le \text{Serious} \mid \mathbf{x})$:**
  - Verified TreeSHAP additivity max error: **$2.165 \times 10^{-15}$**.
  - Top global drivers (mean $|\phi_j|$): `Number_of_Vehicles` (0.0606), `Police_Force` (0.0215), `Urban_or_Rural_Area_2` (0.0215), `Speed_limit` (0.0211), `Road_Type_Single carriageway` (0.0179).

---

## 5. Conclusion & Limitations
Enforcing strict prediction-time feature hygiene on 1.5M UK DfT records exposes two critical realities missed by prior studies: (1) unweighted multiclass models reporting ~85% accuracy collapse to the Slight majority class, and (2) under 1.29% Fatal rarity without post-accident leakage, calibrating probabilities (`ECE = 0.0069`) conflicts with naive cost-matrix Fatal recall unless cost weights are re-tuned to calibrated odds, and marginal split conformal prediction leaves the minority Fatal class with 0% coverage. Future work will incorporate **class-conditional (Mondrian) conformal quantiles** and **cost-multiplier optimization on calibrated probabilities**.
