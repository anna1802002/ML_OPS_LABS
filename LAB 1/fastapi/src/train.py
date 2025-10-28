from pathlib import Path
import json, time, hashlib
import joblib
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

from data import load_data, split_data

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "iris_model.pkl"        
META_PATH = MODEL_DIR / "metadata.json"

if __name__ == "__main__":
    X, y, feature_names, target_names = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    joblib.dump(pipe, MODEL_PATH)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None

    acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred).tolist()
    auc = float(roc_auc_score(y_test, y_prob)) if y_prob is not None else None

    example_array = list(map(float, X_test[0].tolist()))
    example_named = {feature_names[i]: float(example_array[i]) for i in range(len(feature_names))}

    version = hashlib.sha1((str(time.time()) + str(acc)).encode()).hexdigest()[:8]
    meta = {
        "dataset": "breast_cancer_wisconsin_diagnostic",
        "model_name": "LogisticRegression+StandardScaler",
        "version": version,
        "trained_at": int(time.time()),
        "metrics": {"accuracy": acc, "roc_auc": auc, "confusion_matrix": cm},
        "feature_order": feature_names,               
        "n_features": len(feature_names),
        "target_names": target_names,                 
        "example": {
            "array": example_array,                   
            "named": example_named                    
        }
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    print(f"Saved model → {MODEL_PATH}")
    print(f"Saved metadata → {META_PATH}")
