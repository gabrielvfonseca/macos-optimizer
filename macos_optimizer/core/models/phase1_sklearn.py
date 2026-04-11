"""
models/phase1_sklearn.py -- Gradient Boosting regression + classification
Trains on accumulated snapshot data, serialises models to disk.
Auto-retrains every hour when called from the agent.
"""

import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from macos_optimizer.core.features import FEATURE_DIM, load_training_data

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent
REG_PATH = MODELS_DIR / "ram_regressor.pkl"
CLF_PATH = MODELS_DIR / "spike_classifier.pkl"
META_PATH = MODELS_DIR / "model_meta.pkl"
MIN_SAMPLES = 100  # won't train below this
RETRAIN_EVERY = 3600  # seconds


def build_regressor() -> Pipeline:
    """Builds the Gradient Boosting Regressor pipeline."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    min_samples_leaf=5,
                    random_state=42,
                ),
            ),
        ]
    )


def build_classifier() -> Pipeline:
    """Builds the Calibrated Gradient Boosting Classifier pipeline."""
    base = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        min_samples_leaf=5,
        random_state=42,
    )
    # Calibrate probabilities for reliable confidence scores
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", CalibratedClassifierCV(base, method="isotonic", cv=3)),
        ]
    )


def _train_and_evaluate_regressor(
    features_train: np.ndarray,
    y_ram_train: np.ndarray,
    features_test: np.ndarray,
    y_ram_test: np.ndarray,
) -> Tuple[Any, float]:
    """Trains the regressor and returns the model and its MAE score."""
    reg = build_regressor()
    reg.fit(features_train, y_ram_train)
    y_ram_pred = reg.predict(features_test)
    mae = mean_absolute_error(y_ram_test, y_ram_pred)
    logger.info("Regressor MAE: %.2f%% RAM", mae)
    return reg, mae


def _train_and_evaluate_classifier(
    features_train: np.ndarray,
    y_spike_train: np.ndarray,
    features_test: np.ndarray,
    y_spike_test: np.ndarray,
) -> Tuple[Any, float]:
    """Trains the classifier and returns the model and its AUC score."""
    clf = build_classifier()
    clf.fit(features_train, y_spike_train)
    y_spike_prob = clf.predict_proba(features_test)[:, 1]
    auc = (
        roc_auc_score(y_spike_test, y_spike_prob)
        if len(np.unique(y_spike_test)) > 1
        else 0.5
    )
    logger.info("Classifier AUC: %.3f", auc)
    return clf, auc


def train(conn: sqlite3.Connection) -> Tuple[bool, Dict]:
    """
    Train both models. Returns (success, metrics_dict).
    """
    features, y_ram, y_spike = load_training_data(conn)

    if len(features) < MIN_SAMPLES:
        logger.warning(
            "Insufficient data (%d samples, need %d)", len(features), MIN_SAMPLES
        )
        return False, {"error": f"Need {MIN_SAMPLES} samples, have {len(features)}"}

    spike_rate = float(np.mean(y_spike))
    logger.info("Training on %d samples. Spike rate: %.1f%%", len(features), spike_rate * 100)

    (
        features_train,
        features_test,
        y_ram_train,
        y_ram_test,
        y_spike_train,
        y_spike_test,
    ) = train_test_split(features, y_ram, y_spike, test_size=0.2, random_state=42)

    reg, mae = _train_and_evaluate_regressor(
        features_train, y_ram_train, features_test, y_ram_test
    )
    clf, auc = _train_and_evaluate_classifier(
        features_train, y_spike_train, features_test, y_spike_test
    )

    joblib.dump(reg, REG_PATH)
    joblib.dump(clf, CLF_PATH)

    meta = {
        "trained_at": time.time(),
        "n_samples": len(features),
        "spike_rate": spike_rate,
        "reg_mae": mae,
        "clf_auc": auc,
        "feature_dim": FEATURE_DIM,
    }
    joblib.dump(meta, META_PATH)

    # Restrict model file permissions to owner-only (mitigates tampered-pickle attacks)
    for p in (REG_PATH, CLF_PATH, META_PATH):
        os.chmod(p, 0o600)

    logger.info("Models saved.")
    return True, meta


def load_models() -> Tuple[Optional[object], Optional[object], Optional[Dict]]:
    """Load persisted models. Returns (regressor, classifier, meta) or Nones."""
    try:
        reg = joblib.load(REG_PATH)
        clf = joblib.load(CLF_PATH)
        meta = joblib.load(META_PATH) if META_PATH.exists() else {}
        return reg, clf, meta
    except (FileNotFoundError, joblib.externals.loky.process_executor.TerminatedWorkerError) as e:
        logger.error("Failed to load models: %s", e)
        return None, None, None


def predict(reg, clf, features: np.ndarray) -> Dict:
    """
    Run inference. Returns prediction dict with all signals.
    """
    feat = features.reshape(1, -1)
    ram_pred = float(reg.predict(feat)[0])
    spike_prob = float(clf.predict_proba(feat)[0, 1])

    return {
        "ram_pred_pct": round(ram_pred, 2),
        "spike_prob": round(spike_prob, 4),
        "spike_likely": spike_prob > 0.65,
        "spike_certain": spike_prob > 0.85,
        "severity": (
            "critical"
            if spike_prob > 0.85
            else "high"
            if spike_prob > 0.65
            else "medium"
            if spike_prob > 0.40
            else "low"
        ),
    }
