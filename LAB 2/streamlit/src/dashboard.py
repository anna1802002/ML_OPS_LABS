import json
from typing import Dict, Any, Optional, List

import requests
import streamlit as st
import pandas as pd
from streamlit.logger import get_logger


FASTAPI_BACKEND_ENDPOINT = "http://localhost:8000"

LOGGER = get_logger(__name__)


def _hc(base: str) -> bool:
    try:
        r = requests.get(f"{base.rstrip('/')}/", timeout=5)
        return r.status_code == 200
    except Exception as e:
        LOGGER.error(e)
        return False

def _info(base: str) -> Optional[Dict[str, Any]]:
    try:
        r = requests.get(f"{base.rstrip('/')}/info", timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception as e:
        LOGGER.error(e)
    return None

def _sample(base: str) -> Optional[Dict[str, Any]]:
    try:
        r = requests.get(f"{base.rstrip('/')}/sample", timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception as e:
        LOGGER.error(e)
    return None

def _post(base: str, path: str, payload: Dict[str, Any]) -> requests.Response:
    return requests.post(f"{base.rstrip('/')}{path}", json=payload, timeout=20)

def _bar_probs(prob_dict: Dict[str, float]):
    try:
        df = pd.DataFrame(
            {"class": list(prob_dict.keys()), "probability": list(prob_dict.values())}
        ).set_index("class")
        st.bar_chart(df)
    except Exception as e:
        LOGGER.warning(f"Could not render probabilities: {e}")


def run():
    st.set_page_config(page_title="Breast Cancer Prediction Demo", page_icon="🩺")
    st.title("Breast Cancer Prediction (Streamlit × FastAPI)")

    
    with st.sidebar:
        st.subheader("Backend")
        backend = st.text_input(
            "FastAPI URL",
            value=st.session_state.get("backend_url", FASTAPI_BACKEND_ENDPOINT),
            help="If your server runs on a different host/port, change this.",
        )
        st.session_state["backend_url"] = backend

        if _hc(backend):
            st.success("Backend online ✅")
        else:
            st.error("Backend offline ❌")
            st.stop()

        info = _info(backend)
        if not info:
            st.error("Could not fetch /info. Make sure you ran train.py and the server is up.")
            st.stop()

       
        with st.expander("Model / Dataset Info"):
            st.write(f"**Dataset:** {info.get('dataset','?')}")
            st.write(f"**Model:** {info.get('model_name','?')}  |  **Version:** {info.get('version','?')}")
            st.write(f"**n_features:** {info.get('n_features','?')}")
            metrics = info.get("metrics") or {}
            if metrics:
                st.write("**Metrics:**", metrics)
            st.caption("Full metadata:")
            st.json(info)

        n_features = int(info.get("n_features", 0))
        feature_order = info.get("feature_order", [])
        target_names = info.get("target_names", [])

        st.subheader("Input")
        mode = st.radio(
            "Choose input format",
            options=["Array (list of numbers)", "Named (feature_name → value)", "Batch (multiple arrays)"],
            help="Use Named if you want to send a dict without worrying about order."
        )

        use_sample = st.checkbox("Prefill from /sample", value=True)
        sample = _sample(backend) if use_sample else None

        uploader = st.file_uploader("Or upload a JSON file", type=["json"], help="Must match the selected mode.")
        raw_text = ""

        if mode == "Array (list of numbers)":
            default_payload = {"features": sample["array_payload"]["features"]} if sample else {"features": []}
            st.caption("Body for POST /predict")
            raw_text = st.text_area("JSON body", value=json.dumps(default_payload, indent=2), height=220)
        elif mode == "Named (feature_name → value)":
            default_payload = {"features": sample["named_payload"]["features"]} if sample else {"features": {}}
            st.caption("Body for POST /predict/byname")
            raw_text = st.text_area("JSON body", value=json.dumps(default_payload, indent=2), height=320)
        else:
            default_payload = {"items": [sample["array_payload"]["features"], sample["array_payload"]["features"]]} if sample else {"items": []}
            st.caption("Body for POST /predict/batch")
            raw_text = st.text_area("JSON body", value=json.dumps(default_payload, indent=2), height=280)

        payload_from_file = None
        if uploader is not None:
            try:
                payload_from_file = json.load(uploader)
                st.success("Loaded JSON file ✅")
                st.write("Preview:")
                st.json(payload_from_file)
            except Exception as e:
                st.error("Invalid JSON file.")
                LOGGER.error(e)

        predict_button = st.button("Predict", type="primary")

    result_slot = st.empty()
    detail_slot = st.empty()

    if predict_button:
        body_str = json.dumps(payload_from_file, indent=2) if payload_from_file else raw_text

        if not body_str.strip():
            st.warning("Please provide a request body.")
            return
        try:
            body = json.loads(body_str)
        except Exception as e:
            st.error("Your JSON is invalid.")
            with st.expander("Parse error"):
                st.code(str(e))
            return

        try:
            if mode == "Array (list of numbers)":
                # Accept {"features":[...]} or {"array_payload":{"features":[...]}}
                if "features" in body and isinstance(body["features"], list):
                    feats = body["features"]
                elif "array_payload" in body and "features" in body["array_payload"]:
                    feats = body["array_payload"]["features"]
                else:
                    st.error("Expected JSON like: {\"features\": [ ... ]}")
                    return

                if len(feats) != n_features:
                    st.error(f"Expected {n_features} features, got {len(feats)}. See /info → feature_order.")
                    return

                with st.spinner("Calling /predict..."):
                    r = _post(backend, "/predict", {"features": feats})

            elif mode == "Named (feature_name → value)":
                if "features" in body and isinstance(body["features"], dict):
                    named = body["features"]
                elif "named_payload" in body and "features" in body["named_payload"]:
                    named = body["named_payload"]["features"]
                else:
                    st.error("Expected JSON like: {\"features\": {\"feature_name\": value, ...}}")
                    return

                if set(named.keys()) != set(feature_order):
                    st.error("Named payload must include all features. See /info → feature_order.")
                    return

                with st.spinner("Calling /predict/byname..."):
                    r = _post(backend, "/predict/byname", {"features": named})

            else: 
                items = body.get("items", [])
                if not isinstance(items, list) or not items:
                    st.error("Expected JSON like: {\"items\": [[...],[...]]}")
                    return
                for i, arr in enumerate(items):
                    if len(arr) != n_features:
                        st.error(f"Item {i}: expected {n_features} features, got {len(arr)}.")
                        return
                with st.spinner("Calling /predict/batch..."):
                    r = _post(backend, "/predict/batch", {"items": items})

        except Exception as e:
            st.error("Could not reach backend. Check URL/port.")
            LOGGER.error(e)
            return

        if r.status_code != 200:
            st.error(f"Server returned {r.status_code}")
            with st.expander("Server message"):
                try:
                    st.json(r.json())
                except Exception:
                    st.text(r.text)
            return

        try:
            data = r.json()
        except Exception:
            data = r.text

        if mode == "Batch (multiple arrays)":
            result_slot.success("Batch predicted ✅")
            detail_slot.json(data)
            if isinstance(data, list) and data and isinstance(data[0], dict) and "probabilities" in data[0]:
                st.markdown("**Class probabilities for item 1**")
                _bar_probs(data[0]["probabilities"])
        else:
            label = data.get("label") if isinstance(data, dict) else None
            if label is not None:
                result_slot.success(f"Prediction: **{label}**")
            else:
                result_slot.info("Response received (see details).")
            detail_slot.json(data)
            probs = data.get("probabilities") if isinstance(data, dict) else None
            if isinstance(probs, dict):
                st.markdown("**Class probabilities**")
                _bar_probs(probs)

        st.caption(f"Backend: {backend} • Version: {info.get('version','?')} • Dataset: {info.get('dataset','?')}")

if __name__ == "__main__":
    run()
