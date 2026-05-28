"""Offline training script. Run locally to (re)generate model artifacts.

Usage:
    uv run python train_models.py
"""
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from utils import load_data, preprocess

MODELS = {
    "random_forest": RandomForestClassifier(random_state=0),
    "svc": SVC(),
    "logistic_regression": LogisticRegression(max_iter=1000),
}


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess(df)
    out = Path("models")
    out.mkdir(exist_ok=True)
    for name, clf in MODELS.items():
        clf.fit(X_train, y_train)
        path = out / f"{name}.joblib"
        joblib.dump(clf, path)
        acc = clf.score(X_test, y_test)
        size_kb = path.stat().st_size / 1024
        print(f"{name:20s} acc={acc:.4f}  size={size_kb:7.1f} KB  -> {path}")


if __name__ == "__main__":
    main()
