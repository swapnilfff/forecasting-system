from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

# Load model
model = joblib.load(
    'models/best_model.pkl'
)

FEATURES = [
    'lag_1',
    'lag_7',
    'lag_30',
    'rolling_mean_7',
    'rolling_std_7',
    'day_of_week',
    'month',
    'week',
    'holiday'
]

@app.get("/")
def home():

    return {
        "message": "Forecast API Running"
    }

# @app.post("/predict")
# def predict(data: dict):

#     input_df = pd.DataFrame([data])

#     prediction = model.predict(
#         input_df[FEATURES]
#     )

#     return {
#         "forecast": prediction.tolist()
#     } 

@app.post("/predict")
def predict(data: dict):

    input_df = pd.DataFrame([data])

    prediction = model.predict(
        input_df[FEATURES]
    )

    # Print in terminal
    print("Prediction:", prediction)

    return {
        "forecast": prediction.tolist()
    }