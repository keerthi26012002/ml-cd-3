from fastapi import FastAPI
import joblib
import os

app = FastAPI(
    title="ML CD Project",
    version="1.0.0"
)

MODEL_PATH = "models/model.pkl"

model = None

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)


@app.get("/")
def home():
    return {
        "message": "Continuous Deployment Pipeline is Working!"
    }


@app.get("/health")
def health():
    return {
        "status": "Healthy"
    }


@app.get("/model")
def model_status():
    if model:
        return {"model": "Loaded Successfully"}
    return {"model": "Model Not Found"}