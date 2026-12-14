
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

# Load trained ML model
model = joblib.load("model.pkl") 


class PredictionInput(BaseModel):
    features: list[float]


@app.get("/")
def home():
    return {
        "message": "My first ML API is running!"
    }


@app.post("/predict")
def predict(data: PredictionInput):
    prediction = model.predict([data.features])

    return {
        "prediction": int(prediction[0])
    }
