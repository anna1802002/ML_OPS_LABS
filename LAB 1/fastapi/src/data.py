from typing import Tuple, List
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

def load_data() -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    
    ds = load_breast_cancer()
    X: np.ndarray = ds.data
    y: np.ndarray = ds.target
    feature_names: List[str] = list(ds.feature_names)
    target_names: List[str] = list(ds.target_names)  # ["malignant","benign"]
    return X, y, feature_names, target_names

def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
