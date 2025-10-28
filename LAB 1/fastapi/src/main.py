import time, uuid
from typing import Optional, Dict, Any, List
from fastapi import FastAPI, status, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from predict import predict_data, load_artifacts

app = FastAPI(title="Breast Cancer API (Customized)", version="3.0.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    req_id = str(uuid.uuid4())[:8]
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Process-Time"] = f"{time.perf_counter() - start:.4f}"
    return response


class ArrayPayload(BaseModel):
   
    features: List[float] = Field(..., description="List of numeric features (length = n_features)")

class NamedPayload(BaseModel):
   
    features: Dict[str, float] = Field(..., description="Dict of feature_name -> value")

class BatchArrayRequest(BaseModel):
    items: List[List[float]] = Field(..., description="List of feature arrays")

class PredictionOut(BaseModel):
    response: int
    label: Optional[str] = None
    probabilities: Optional[Dict[str, float]] = None
    model_version: Optional[str] = None
    model_name: Optional[str] = None

@app.get("/", status_code=status.HTTP_200_OK)
async def health_ping():
    return {"status": "healthy"}

@app.get("/info")
async def info():
    _, meta = load_artifacts()
    if not meta:
        raise HTTPException(status_code=404, detail="Model metadata not found.")
    return meta

@app.get("/sample")
async def sample():
    
    _, meta = load_artifacts()
    if not meta or "example" not in meta:
        raise HTTPException(status_code=404, detail="No example in metadata (retrain).")
    return {
        "array_payload": {"features": meta["example"]["array"]},
        "named_payload": {"features": meta["example"]["named"]},
        "n_features": meta.get("n_features"),
        "feature_order": meta.get("feature_order"),
        "target_names": meta.get("target_names"),
    }

def _ensure_length(arr: List[float], expected: int):
    if len(arr) != expected:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {expected} features, got {len(arr)}."
        )

@app.post("/predict", response_model=PredictionOut)
async def predict_array(payload: ArrayPayload):
    model, meta = load_artifacts()
    n = int(meta.get("n_features", 0))
    if n <= 0:
        raise HTTPException(status_code=500, detail="Missing n_features in metadata. Retrain the model.")
    _ensure_length(payload.features, n)

 
    pred = predict_data([payload.features])
    idx = int(pred["response"][0])
    names = meta.get("target_names") or []
    label = names[idx] if 0 <= idx < len(names) else None

    probs_list = pred.get("probabilities") or []
    probs = probs_list[0] if probs_list else None

    return PredictionOut(
        response=idx,
        label=label,
        probabilities=probs,
        model_version=pred.get("model_version"),
        model_name=pred.get("model_name"),
    )

@app.post("/predict/byname", response_model=PredictionOut)
async def predict_byname(payload: NamedPayload):
    model, meta = load_artifacts()
    order: List[str] = meta.get("feature_order") or []
    if not order:
        raise HTTPException(status_code=500, detail="Missing feature_order in metadata. Retrain the model.")

    
    try:
        vec = [float(payload.features[name]) for name in order]
    except KeyError as ke:
        raise HTTPException(status_code=400, detail=f"Missing feature: {str(ke)}")
    except ValueError:
        raise HTTPException(status_code=400, detail="All feature values must be numeric.")

    
    pred = predict_data([vec])
    idx = int(pred["response"][0])
    names = meta.get("target_names") or []
    label = names[idx] if 0 <= idx < len(names) else None

    probs_list = pred.get("probabilities") or []
    probs = probs_list[0] if probs_list else None

    return PredictionOut(
        response=idx,
        label=label,
        probabilities=probs,
        model_version=pred.get("model_version"),
        model_name=pred.get("model_name"),
    )

@app.post("/predict/batch", response_model=List[PredictionOut])
async def predict_batch(payload: BatchArrayRequest):
    model, meta = load_artifacts()
    n = int(meta.get("n_features", 0))
    if n <= 0:
        raise HTTPException(status_code=500, detail="Missing n_features in metadata. Retrain the model.")

    for i, arr in enumerate(payload.items):
        if len(arr) != n:
            raise HTTPException(status_code=400, detail=f"Item {i}: expected {n} features, got {len(arr)}.")

    pred = predict_data(payload.items)
    names = meta.get("target_names") or []
    probs_list = pred.get("probabilities") or []

    out: List[PredictionOut] = []
    for i, idx in enumerate(pred["response"]):
        label = names[idx] if 0 <= idx < len(names) else None
        probs = probs_list[i] if i < len(probs_list) else None
        out.append(PredictionOut(
            response=int(idx),
            label=label,
            probabilities=probs,
            model_version=pred.get("model_version"),
            model_name=pred.get("model_name"),
        ))
    return out
