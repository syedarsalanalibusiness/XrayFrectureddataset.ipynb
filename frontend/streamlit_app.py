"""Streamlit user interface for the Weapon X-Ray Detection API."""

from __future__ import annotations

import base64
import os

import requests
import streamlit as st


API_URL = st.secrets.get("API_URL", os.getenv("API_URL", "http://127.0.0.1:8000")).rstrip("/")

st.set_page_config(page_title="Weapon X-Ray Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ Weapon Detection in X-Ray Images")
st.caption("Upload an X-ray image to detect weapons using a fine-tuned YOLOv11 model.")

with st.sidebar:
    st.header("Settings")
    confidence = st.slider("Minimum confidence", 0.05, 0.95, 0.25, 0.05)
    st.caption(f"API: {API_URL}")
    if st.button("Check API status"):
        try:
            response = requests.get(f"{API_URL}/health", timeout=15)
            response.raise_for_status()
            st.json(response.json())
        except requests.RequestException:
            st.error("API is not reachable. Check API_URL or start the FastAPI backend.")

upload = st.file_uploader("Choose an X-ray image", type=["jpg", "jpeg", "png", "webp"])

if upload:
    left, right = st.columns(2)
    with left:
        st.subheader("Original image")
        st.image(upload, use_container_width=True)

    if st.button("Detect weapon", type="primary", use_container_width=True):
        with st.spinner("Running YOLOv11 prediction..."):
            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    params={"confidence": confidence},
                    files={"file": (upload.name, upload.getvalue(), upload.type)},
                    timeout=120,
                )
                response.raise_for_status()
                result = response.json()
            except requests.HTTPError:
                try:
                    message = response.json().get("detail", response.text)
                except ValueError:
                    message = response.text
                st.error(f"Prediction failed: {message}")
            except requests.RequestException as exc:
                st.error(f"Could not reach the API: {exc}")
            else:
                with right:
                    st.subheader("Detection result")
                    annotated = base64.b64decode(result["annotated_image_base64"])
                    st.image(annotated, use_container_width=True)

                detections = result["detections"]
                if not detections:
                    st.success("No weapon detected at the selected confidence threshold.")
                else:
                    st.warning(f"{result['count']} object(s) detected")
                    st.dataframe(
                        [
                            {
                                "Weapon": item["class_name"],
                                "Confidence": f"{item['confidence']:.1%}",
                                "Bounding box": item["box"],
                            }
                            for item in detections
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )
else:
    st.info("Upload a JPG, PNG, or WEBP X-ray image to begin.")
