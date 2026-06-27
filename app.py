from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="TernakPark ML Service")

model = joblib.load('model.pkl')
le_gender = joblib.load('le_gender.pkl')
le_pen = joblib.load('le_pen.pkl')

class PredictionInput(BaseModel):
    initial_weight: float
    age_days: int
    feed_silase: float
    feed_concentrate: float
    gender: str
    pen_category: str

class PredictionOutput(BaseModel):
    gain: float
    confidence: float

@app.post("/predict", response_model=PredictionOutput)
async def predict(input: PredictionInput):
    try:
        if input.gender not in le_gender.classes_:
            gender_enc = le_gender.transform(['male'])[0]
        else:
            gender_enc = le_gender.transform([input.gender])[0]

        if input.pen_category not in le_pen.classes_:
            pen_enc = le_pen.transform(['Fattening'])[0]
        else:
            pen_enc = le_pen.transform([input.pen_category])[0]

        features = np.array([[
            input.initial_weight, input.age_days,
            input.feed_silase, input.feed_concentrate,
            gender_enc, pen_enc
        ]])

        predictions = [tree.predict(features)[0] for tree in model.estimators_]
        gain = float(np.mean(predictions))
        std = float(np.std(predictions))
        confidence = 1 - (std / (gain + 1e-6))
        confidence = max(0.5, min(0.95, confidence))

        return {"gain": round(gain, 3), "confidence": round(confidence, 2)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
