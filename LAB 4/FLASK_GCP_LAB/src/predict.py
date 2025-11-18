import os
import joblib
import numpy as np
from train import run_training

MODEL_PATH = 'model/model.pkl'

def _ensure_model():
    if not os.path.exists(MODEL_PATH):
        os.makedirs('model', exist_ok=True)
        print('[predict] model not found; training now...')
        run_training()
    return joblib.load(MODEL_PATH)

_model = None

def predict_iris(sepal_length, sepal_width, petal_length, petal_width):
    global _model
    if _model is None:
        _model = _ensure_model()
    X = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    return _model.predict(X)[0]

def predict_batch(rows):
    """rows = list of [sepal_length, sepal_width, petal_length, petal_width]"""
    global _model
    if _model is None:
        _model = _ensure_model()
    X = np.array(rows, dtype=float)
    return _model.predict(X).tolist()
