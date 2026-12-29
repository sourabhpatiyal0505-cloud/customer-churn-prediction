
from fastapi import FastAPI
from pydantic import BaseModel
from pathlib import Path
import pandas as pd
import joblib

# Load trained model
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict whether a customer is likely to churn.",
    version="1.0.0"
)

# Customer input schema
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running!"
    }


@app.post("/predict")
def predict_churn(customer: CustomerData):

    customer_data = pd.DataFrame([customer.model_dump()])

    prediction = model.predict(customer_data)[0]
    probability = model.predict_proba(customer_data)[0][1]

    return {
        "churn_prediction": int(prediction),
        "result": "Customer likely to churn"
                  if prediction == 1
                  else "Customer likely to stay",
        "churn_probability": round(float(probability), 4)
    }
