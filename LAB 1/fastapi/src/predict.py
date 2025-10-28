from functools import lru_cache
from pathlib import Path
import json
import joblib
import numpy as np
from typing import Dict, Any, List, Tuple

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model" / "iris_model.pkl"
META_PATH = ROOT / "model" / "metadata.json"

@lru_cache(maxsize=1)
def load_artifacts() -> Tuple[Any, Dict[str, Any]]:
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}
    return model, meta

def predict_data(X: List[List[float]]) -> Dict[str, Any]:
    """
    Accepts a matrix of shape (n, n_features).
    Returns dict with predictions, probabilities (if available), and model info.
    """
    model, meta = load_artifacts()
    arr = np.asarray(X, dtype=float)
    y_pred = model.predict(arr)

    out: Dict[str, Any] = {
        "response": y_pred.tolist(),
        "model_version": meta.get("version"),
        "model_name": meta.get("model_name"),
    }
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(arr)
        names = meta.get("target_names") or [str(i) for i in range(probs.shape[1])]
        proba_list = []
        for row in probs:
            proba_list.append({names[i]: float(row[i]) for i in range(len(names))})
        out["probabilities"] = proba_list

    return out
