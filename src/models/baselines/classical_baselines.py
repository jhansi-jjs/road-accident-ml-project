"""
src/models/baselines/classical_baselines.py
Unified wrappers for standard multiclass baselines:
- Multiclass Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (LinearSVC with calibration for valid probabilities)
"""

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from src.utils.seed import set_global_seed

def get_baseline_models(seed: int = 42):
    """
    Returns a dictionary of configured classical multiclass baseline models.
    """
    set_global_seed(seed)
    
    models = {
        "Logistic Regression (Multiclass)": LogisticRegression(
            solver="saga",
            max_iter=500,
            random_state=seed,
            class_weight=None
        ),
        "Decision Tree (Multiclass)": DecisionTreeClassifier(
            max_depth=12,
            min_samples_split=20,
            random_state=seed
        ),
        "Random Forest (Multiclass)": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            n_jobs=-1,
            random_state=seed
        ),
        "Support Vector Machine (Multiclass)": CalibratedClassifierCV(
            estimator=LinearSVC(dual=False, max_iter=2000, random_state=seed),
            cv=3
        )
    }
    return models
