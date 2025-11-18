import argparse
import json
import pathlib
import pickle

from joblib import load
from sklearn.metrics import accuracy_score


def main():
    parser = argparse.ArgumentParser(description="Evaluate saved model with matching timestamp.")
    parser.add_argument("--timestamp", required=True, help="same timestamp used in training")
    args = parser.parse_args()
    ts = args.timestamp

    root = pathlib.Path(".")
    model_path = root / "models" / f"model_{ts}.joblib"

    with open(root / "data" / "X_test.pickle", "rb") as f:
        X_test = pickle.load(f)
    with open(root / "data" / "y_test.pickle", "rb") as f:
        y_test = pickle.load(f)

    clf = load(model_path)
    acc = float(accuracy_score(y_test, clf.predict(X_test)))

   
    metrics_path = root / f"metrics_{ts}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"accuracy": acc}, f, indent=2)

    print(f"[eval] accuracy={acc:.4f}")
    print(f"[eval] saved -> {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
