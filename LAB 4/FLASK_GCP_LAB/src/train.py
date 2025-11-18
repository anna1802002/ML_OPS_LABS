import os
import joblib
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

DATA_PATH = Path("data/IRIS.csv")
MODEL_PATH = Path("model/model.pkl")

def load_or_create_iris_csv() -> pd.DataFrame:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        iris = load_iris(as_frame=True)
        df = iris.frame.copy()
        
        df = df.rename(columns={"target": "species"})
        
        df["species"] = df["species"].map(dict(enumerate(iris.target_names)))
        df.to_csv(DATA_PATH, index=False)
        print(f"[train] created {DATA_PATH} from sklearn iris")
    return pd.read_csv(DATA_PATH)

def run_training():
    df = load_or_create_iris_csv()

    X = df.drop('species', axis=1)
    y = df['species']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=26, stratify=y
    )

    model = LogisticRegression(random_state=26, max_iter=500)
    model.fit(X_train, y_train)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f'[train] saved -> {MODEL_PATH}')

if __name__ == '__main__':
    run_training()
