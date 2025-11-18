import argparse
import pathlib
import pickle
from datetime import datetime

from joblib import dump
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def main():
    parser = argparse.ArgumentParser(description="Train a tiny DecisionTree on synthetic data.")
    parser.add_argument("--timestamp", required=True, help="e.g., 20251117_203000")
    args = parser.parse_args()
    ts = args.timestamp

   
    X, y = make_classification(
        n_samples=1200,   
        n_features=10,     
        n_informative=6,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        shuffle=True,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=7, stratify=y
    )


    clf = DecisionTreeClassifier(max_depth=6, random_state=7)
    clf.fit(X_train, y_train)

   
    root = pathlib.Path(".")
    root.joinpath("data").mkdir(exist_ok=True)
    root.joinpath("models").mkdir(exist_ok=True)

    with open(root / "data" / "X_test.pickle", "wb") as f:
        pickle.dump(X_test, f)
    with open(root / "data" / "y_test.pickle", "wb") as f:
        pickle.dump(y_test, f)

    model_path = root / "models" / f"model_{ts}.joblib"
    dump(clf, model_path)

    print(f"[train] saved model -> {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
