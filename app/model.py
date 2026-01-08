import tensorflow as tf
import numpy as np
from pathlib import Path

# =========================
# Model registry
# =========================
AVAILABLE_MODELS = {
    "v1": "models/best_transfer_learning_model.h5"
}

current_model_version = "v1"
model = None

CLASS_LABELS = ["cat", "dog"]  # change if needed

# =========================
# Load model
# =========================
def load_model(model_path: str = None):
    global model

    if model_path is None:
        model_path = AVAILABLE_MODELS[current_model_version]

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")

    model = tf.keras.models.load_model(model_path)
    return model

# =========================
# Switch model version
# =========================
def load_model_by_version(version: str):
    global current_model_version, model

    if version not in AVAILABLE_MODELS:
        raise ValueError("Model version not found")

    current_model_version = version
    model = load_model(AVAILABLE_MODELS[version])
    return model

# =========================
# Prediction
# =========================
def predict(model, tensor):
    preds = model.predict(tensor)
    confidence = float(np.max(preds))
    idx = int(np.argmax(preds))

    return {
        "class": CLASS_LABELS[idx],
        "confidence": round(confidence, 4),
        "probabilities": {
            label: round(float(prob), 4)
            for label, prob in zip(CLASS_LABELS, preds[0])
        }
    }
