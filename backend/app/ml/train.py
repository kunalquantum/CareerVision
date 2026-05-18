"""
Training script for CareerVision ML models.

Run from the backend/ directory:
    python -m app.ml.train

Trained models are saved to app/ml/models/ as .joblib files.
"""
from __future__ import annotations
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from .synthetic_data import generate, CAREER_NAMES, FEATURE_NAMES

MODELS_DIR = Path(__file__).parent / "models"
CAREER_MODEL_PATH = MODELS_DIR / "career_predictor.joblib"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
META_PATH = MODELS_DIR / "meta.joblib"


def train(n_samples: int = 8000, verbose: bool = True) -> None:
    MODELS_DIR.mkdir(exist_ok=True)

    if verbose:
        print(f"Generating {n_samples} synthetic training samples...")
    t0 = time.time()
    X, y = generate(n_samples=n_samples)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    base = GradientBoostingRegressor(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.8,
        min_samples_leaf=5,
        random_state=42,
    )
    model = MultiOutputRegressor(base, n_jobs=-1)

    if verbose:
        print("Training MultiOutputRegressor(GradientBoostingRegressor) ...")
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    y_pred = np.clip(y_pred, 0, 1)
    mae = mean_absolute_error(y_test, y_pred)

    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(model, CAREER_MODEL_PATH)
    joblib.dump({"feature_names": FEATURE_NAMES, "career_names": CAREER_NAMES}, META_PATH)

    elapsed = time.time() - t0
    if verbose:
        print(f"\nTraining complete in {elapsed:.1f}s")
        print(f"  Test MAE: {mae:.4f}")
        print(f"  Models saved to {MODELS_DIR}/")
        print(f"    career_predictor.joblib ({CAREER_MODEL_PATH.stat().st_size // 1024} KB)")


def is_trained() -> bool:
    return CAREER_MODEL_PATH.exists() and SCALER_PATH.exists()


def load_models():
    scaler = joblib.load(SCALER_PATH)
    model = joblib.load(CAREER_MODEL_PATH)
    meta = joblib.load(META_PATH)
    return scaler, model, meta


if __name__ == "__main__":
    train()
