"""serve/main.py — FastAPI app that serves predictions.

Endpoints:
    POST /predict  -> default probability for one applicant
    POST /explain  -> reasons behind the decision (most influential features)

⏳ To be connected to the trained model in upcoming lectures.

Run locally:
    uvicorn src.serve.main:app --reload
"""
from fastapi import FastAPI, HTTPException

app = FastAPI(title="Loan Default Prediction API")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(applicant: dict) -> dict:
    raise HTTPException(status_code=501, detail="Model not trained yet")


@app.post("/explain")
def explain(applicant: dict) -> dict:
    raise HTTPException(status_code=501, detail="Model not trained yet")
