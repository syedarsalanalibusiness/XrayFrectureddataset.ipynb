# Weapon Detection in X-Ray Images — YOLOv11

This project uses a fine-tuned **YOLOv11** model to detect weapons in X-ray images. It has a **FastAPI** backend and a **Streamlit** frontend.

## Files

```text
backend/app.py                  FastAPI upload and prediction API
backend/inference.py            YOLOv11 model inference
backend/models/best.pt          Trained weight (copy this file here)
frontend/streamlit_app.py       Web UI
render.yaml                     Render backend deployment
```

## Put your trained model here

After running your Colab notebook, download:

```text
/content/runs/detect/train/weights/best.pt
```

Copy it to:

```text
backend/models/best.pt
```

Do not deploy before adding this file. The API reports `model_missing` on `/health` until it exists.

## Run locally

Open PowerShell in the project folder and run these in two terminals.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
uvicorn backend.app:app --reload
```

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r frontend\requirements.txt
$env:API_URL="http://127.0.0.1:8000"
streamlit run frontend\streamlit_app.py
```

The FastAPI API docs open at `http://127.0.0.1:8000/docs` and the Streamlit app opens at `http://localhost:8501`.

## Test predictions

In Colab, after training:

```python
from ultralytics import YOLO

model = YOLO("/content/runs/detect/train/weights/best.pt")
model.predict(
    source="/content/test/images",
    conf=0.25,
    save=True,
    project="/content/predictions",
    name="test_results"
)
```

Use the saved images as screenshots in your project report/README.

## Deploy backend — Render

1. Push this project, including `backend/models/best.pt`, to GitHub.
2. In Render select **New + → Blueprint** and choose this repository.
3. Render detects `render.yaml`; click **Apply** then **Deploy**.
4. Copy the backend URL, e.g. `https://weapon-xray-api.onrender.com`.
5. Verify `https://YOUR-BACKEND.onrender.com/health` returns `"status":"ok"`.

## Deploy frontend — Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io) and select **Create app**.
2. Choose this repository and set **Main file path** to `frontend/streamlit_app.py`.
3. In **Advanced settings → Secrets**, add:

```toml
API_URL = "https://YOUR-BACKEND.onrender.com"
```

4. Deploy, then upload a test X-ray image to verify that it returns an annotated prediction.

## Submit on the portal

- **GitHub repository:** `https://github.com/syedarsalanalibusiness/XrayFrectureddataset.ipny`
- **Live application:** Your Streamlit Cloud URL

Also include the backend URL, model metrics (Precision, Recall, mAP50, mAP50-95), dataset source, and prediction screenshots in this README.

> Educational project: output should be reviewed by security personnel and not used as the sole safety decision.
