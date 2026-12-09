# Dataset Acquisition & Preparation Guide

`outputs/cleaned_dataset.csv` (~368 MB) and raw `data/UK_Accident.csv` (~449 MB) are excluded from git via `.gitignore` due to repository size limits. Follow the steps below to obtain and prepare the dataset from the official public source.

---

## 1. Source Dataset & License (Verified)

- **Upstream Official Source:** UK Department for Transport (DfT) **STATS19 Road Safety Data** (Great Britain personal-injury road collisions reported to police, 2005–2014 excluding 2008; **1,504,150 collision records**, 33 columns).
- **Kaggle Dataset Name:** *Road Accident (United Kingdom (UK)) Dataset* (`devansodariya/road-accident-united-kingdom-uk-dataset`)
  - Direct URL: https://www.kaggle.com/datasets/devansodariya/road-accident-united-kingdom-uk-dataset
  - Target filename inside archive: `UK_Accident.csv`
- **Upstream Data License:** **UK Open Government Licence (OGL) v3.0** (https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Allows free copying, adaptation, and commercial/non-commercial use with attribution to the UK Department for Transport (*"Contains public sector information licensed under the Open Government Licence v3.0"*).

### Target Distribution (`Accident_Severity`)
- `1` (**Fatal / High**): 19,441 records (**1.29%**)
- `2` (**Serious / Medium**): 204,504 records (**13.60%**)
- `3` (**Slight / Low**): 1,280,205 records (**85.11%**)

---

## 2. Step-by-Step Setup

### Step A: Download `UK_Accident.csv`
**Option 1 — Kaggle CLI:**
```bash
pip install kaggle
kaggle datasets download -d devansodariya/road-accident-united-kingdom-uk-dataset -p data --unzip
```

**Option 2 — Manual Browser Download:**
1. Open https://www.kaggle.com/datasets/devansodariya/road-accident-united-kingdom-uk-dataset
2. Download the archive and extract `UK_Accident.csv` into `data/UK_Accident.csv`.

### Step B: Prepare `outputs/cleaned_dataset.csv`
Run the reproducible preprocessing CLI:
```bash
python -m src.preprocessing.clean --prepare
```
What `--prepare` does:
1. Drops non-predictive identifiers, coordinates excluded from tabular baselines, and near-empty columns (`Unnamed: 0`, `Accident_Index`, `Location_Easting_OSGR`, `Location_Northing_OSGR`, `Longitude`, `Latitude`, `LSOA_of_Accident_Location`, `Special_Conditions_at_Site`, `Carriageway_Hazards`, `Date`, `Time`, `Local_Authority_(District)`, `Local_Authority_(Highway)`, `1st_Road_Number`, `2nd_Road_Number`).
2. Imputes remaining missing category strings with `"Unknown"`.
3. One-hot encodes `Road_Type`, `Weather_Conditions`, `Road_Surface_Conditions`, `Light_Conditions`, and `Urban_or_Rural_Area` (`drop_first=True`).
4. Writes `outputs/cleaned_dataset.csv` (`1,504,150 x 37` columns before final leakage filtering and residual dummy encoding in `encode.py`).

### Step C: Prediction-Time Leakage Exclusion
When `load_clean_data(strict_dispatch_only=True)` (the default across all evaluation, training, and serving pipelines) runs, it automatically drops post-crash outcome variables (`Number_of_Casualties` and `Did_Police_Officer_Attend_Scene_of_Accident`) before feature encoding.

---

## 3. Code-Path Smoke Testing Without Downloading 449 MB Data

> [!WARNING]
> **SMOKE TEST ONLY — NOT FOR REPORTED RESULTS.**
> Never report metrics generated from synthetic data in papers, README tables, or resumes.

If you only want to verify code imports and schema mechanics without downloading `UK_Accident.csv`, run:
```bash
python -m src.preprocessing.clean --smoke-test
```
This writes a small synthetic test fixture strictly to `outputs/smoke_test_dataset.csv` (never `outputs/cleaned_dataset.csv`) so it cannot contaminate real experimental results.
