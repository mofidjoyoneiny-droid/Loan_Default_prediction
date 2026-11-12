"""serve/main.py — واجهة FastAPI لتقديم التنبؤات.

النقاط:
    POST /predict  ← احتمال تعثّر المقترض
    POST /explain  ← سبب القرار (أهم المتغيرات المؤثرة)

⏳ سيتم ربطها بالنموذج المدرّب في المحاضرات القادمة.

التشغيل محلياً:
    uvicorn src.serve.main:app --reload
"""
from fastapi import FastAPI, HTTPException

app = FastAPI(title="Loan Default Prediction API")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(applicant: dict) -> dict:
    raise HTTPException(status_code=501, detail="النموذج لم يُدرَّب بعد")


@app.post("/explain")
def explain(applicant: dict) -> dict:
    raise HTTPException(status_code=501, detail="النموذج لم يُدرَّب بعد")
