from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.security import APIKeyHeader
from typing import List

from app.preprocessing import preprocess_image
from app.model import (
    load_model,
    predict,
    AVAILABLE_MODELS,
    current_model_version,
    load_model_by_version,
)

from prometheus_fastapi_instrumentator import Instrumentator

# =========================
# Create FastAPI app
# =========================
app = FastAPI(title="Computer Vision API")

# =========================
# Prometheus Metrics
# =========================
Instrumentator().instrument(app).expose(app)

# =========================
# API Key Authentication
# =========================
API_KEY = "mysecretkey"
api_key_header = APIKeyHeader(name="X-API-Key")

def verify_api_key(api_key: str = Depends(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid or missing API Key")

# =========================
# Load default model
# =========================
model = load_model()

# =========================
# Health & root
# =========================
@app.get("/")
def root():
    return {"message": "CV API is running"}

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "current_model": current_model_version
    }

# =========================
# Single prediction
# =========================
@app.post("/predict")
async def predict_image(
    file: UploadFile = File(...),
    api_key: str = Depends(verify_api_key)
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    image_bytes = await file.read()
    tensor = preprocess_image(image_bytes)
    result = predict(model, tensor)

    return {
        "filename": file.filename,
        "prediction": result
    }

# =========================
# Batch prediction
# =========================
@app.post("/predict/batch")
async def predict_batch(
    files: List[UploadFile] = File(...),
    api_key: str = Depends(verify_api_key)
):
    results = []

    for file in files:
        if not file.content_type.startswith("image/"):
            continue

        image_bytes = await file.read()
        tensor = preprocess_image(image_bytes)
        result = predict(model, tensor)

        results.append({
            "filename": file.filename,
            "prediction": result
        })

    return {"predictions": results}

# =========================
# Model versioning
# =========================
@app.get("/models")
async def list_models():
    return {
        "available_models": list(AVAILABLE_MODELS.keys()),
        "current_model": current_model_version
    }

@app.post("/models/{version}")
async def switch_model(
    version: str,
    api_key: str = Depends(verify_api_key)
):
    if version not in AVAILABLE_MODELS:
        raise HTTPException(status_code=404, detail="Model version not found")

    load_model_by_version(version)
    return {"message": f"Switched to model version {version}"}
