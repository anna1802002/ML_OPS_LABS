import os
import json
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def main():
   
    n_estimators = int(os.getenv("N_ESTIMATORS", "120"))
    max_depth = os.getenv("MAX_DEPTH")
    max_depth = int(max_depth) if max_depth not in (None, "", "null") else None
    random_state = 42

    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))

    artifacts = Path("artifacts")
    artifacts.mkdir(parents=True, exist_ok=True)

    model_path = artifacts / "iris_model.pkl"
    joblib.dump(clf, model_path)

    metrics_path = artifacts / "metrics.json"
    metrics_path.write_text(json.dumps({"accuracy": acc, "n_estimators": n_estimators,
                                        "max_depth": max_depth}, indent=2))

    print(f"[OK] Model saved -> {model_path}")
    print(f"[OK] Metrics -> {metrics_path} (accuracy={acc:.4f})")


if __name__ == "__main__":
    main()
