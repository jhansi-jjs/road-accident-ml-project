"""
src/evaluation/cross_validation.py
Stratified 5-Fold Cross-Validation Benchmark Suite.
Preserves the rare 1.29% Fatal class proportion across folds.
Evaluates baselines and ordinal models, recording mean +/- std for publication reporting.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from typing import Dict, List
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler

from src.preprocessing.clean import load_clean_data
from src.preprocessing.encode import preprocess_features, get_stratified_kfolds
from src.evaluation.ordinal_metrics import evaluate_all_ordinal_metrics
from src.utils.seed import set_global_seed
from src.utils.logger import log_experiment

# Models
from src.models.baselines.majority_baseline import MajorityClassBaseline
from src.models.baselines.random_baseline import StratifiedRandomBaseline
from src.models.baselines.classical_baselines import get_baseline_models
from src.models.ordinal.ordinal_logistic import OrdinalLogisticRegression
from src.models.ordinal.ordinal_rf import OrdinalRandomForest
from src.models.ordinal.corn_loss_mlp import CornOrdinalMLPClassifier

ROOT = Path(__file__).resolve().parent.parent.parent
METRICS_DIR = ROOT / "results" / "metrics"

def run_5fold_benchmark(sample_n: int = 25000, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """
    Executes a rigorous stratified 5-fold cross-validation benchmark.
    Reports all metrics (Accuracy, Macro-F1, QWK, Ordinal MAE, Fatal Recall, ECE) as mean +/- std.
    """
    set_global_seed(seed)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Load data
    df = load_clean_data(sample_n=sample_n)
    X, y = preprocess_features(df)
    
    # 2. Setup candidate models
    models_to_test = {
        "Majority Class Baseline": MajorityClassBaseline(),
        "Random Stratified Baseline": StratifiedRandomBaseline(seed=seed),
        **get_baseline_models(seed=seed),
        "Ordinal Logistic Regression": OrdinalLogisticRegression(alpha=1.0),
        "Ordinal Random Forest (Frank & Hall 2001)": OrdinalRandomForest(n_estimators=100, max_depth=15, random_state=seed),
        "CORN Ordinal Tabular MLP": CornOrdinalMLPClassifier(epochs=10, batch_size=256, random_state=seed)
    }
    
    print(f"\n{'='*75}\n[BENCHMARK] Starting Stratified {n_splits}-Fold Cross-Validation\n{'='*75}")
    fold_results = {name: [] for name in models_to_test}
    
    kfolds = list(get_stratified_kfolds(X, y, n_splits=n_splits, seed=seed))
    
    for fold_idx, (train_idx, val_idx) in enumerate(kfolds, 1):
        print(f"\n--- Processing Fold {fold_idx}/{n_splits} ---")
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        # Fit scaler ONLY on fold training data
        scaler = StandardScaler()
        X_tr_scaled = pd.DataFrame(scaler.fit_transform(X_tr), columns=X.columns, index=X_tr.index)
        X_val_scaled = pd.DataFrame(scaler.transform(X_val), columns=X.columns, index=X_val.index)
        
        for name, model_instance in models_to_test.items():
            print(f"  Training: {name} ...", end=" ")
            try:
                # Some models (tree ensembles) can accept raw or scaled, scaled is safe for all
                model_instance.fit(X_tr_scaled, y_tr)
                y_pred = model_instance.predict(X_val_scaled)
                
                y_prob = None
                if hasattr(model_instance, "predict_proba"):
                    y_prob = model_instance.predict_proba(X_val_scaled)
                    
                metrics = evaluate_all_ordinal_metrics(y_val, y_pred, y_prob=y_prob)
                metrics["fold"] = fold_idx
                fold_results[name].append(metrics)
                print(f"Done! (QWK: {metrics['qwk']:.4f}, Macro-F1: {metrics['macro_f1']:.4f}, Fatal Rec: {metrics['fatal_recall']:.4f})")
            except Exception as e:
                print(f"Failed ({str(e)})")
                
    # 3. Aggregate across folds
    summary_rows = []
    for name, fold_list in fold_results.items():
        if not fold_list:
            continue
        df_fold = pd.DataFrame(fold_list)
        
        row = {
            "Model": name,
            "Accuracy (mean +/- std)": f"{df_fold['accuracy'].mean()*100:.2f} +/- {df_fold['accuracy'].std()*100:.2f}%",
            "Macro-F1 (mean +/- std)": f"{df_fold['macro_f1'].mean():.4f} +/- {df_fold['macro_f1'].std():.4f}",
            "QWK (mean +/- std)": f"{df_fold['qwk'].mean():.4f} +/- {df_fold['qwk'].std():.4f}",
            "Ordinal MAE (mean +/- std)": f"{df_fold['ordinal_mae'].mean():.4f} +/- {df_fold['ordinal_mae'].std():.4f}",
            "Fatal Recall (mean +/- std)": f"{df_fold['fatal_recall'].mean()*100:.2f} +/- {df_fold['fatal_recall'].std()*100:.2f}%",
            "ECE (mean +/- std)": f"{df_fold['ece'].mean():.4f} +/- {df_fold['ece'].std():.4f}" if "ece" in df_fold else "N/A"
        }
        summary_rows.append(row)
        
        # Log to reproducibility logger
        log_experiment(
            model_name=name,
            imbalance_method="5-fold CV baseline",
            metrics={
                "cv_qwk_mean": df_fold['qwk'].mean(),
                "cv_macro_f1_mean": df_fold['macro_f1'].mean(),
                "cv_fatal_recall_mean": df_fold['fatal_recall'].mean(),
                "cv_ordinal_mae_mean": df_fold['ordinal_mae'].mean()
            },
            notes=f"Stratified {n_splits}-fold CV over {sample_n} samples"
        )
        
    summary_df = pd.DataFrame(summary_rows)
    out_csv = METRICS_DIR / "benchmark_comparison.csv"
    summary_df.to_csv(out_csv, index=False)
    print(f"\n[BENCHMARK COMPLETE] Saved 5-fold benchmark comparison -> {out_csv}")
    print("\n" + summary_df.to_string(index=False))
    return summary_df

if __name__ == "__main__":
    run_5fold_benchmark(sample_n=20000, n_splits=5)
