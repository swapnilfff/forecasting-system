from src.preprocessing import load_and_preprocess
from src.feature_engineering import create_features

from src.train_arima import train_arima
from src.train_prophet import train_prophet
from src.train_xgboost import train_xgboost
from src.train_lstm import train_lstm

from src.evaluate_models import compare_models
from src.select_best_model import select_best

# Load Data
df = load_and_preprocess(
    'data/raw/Forecasting Case- Study.xlsx'
)

# Features
df = create_features(df)

# Save processed data
df.to_csv(
    'data/processed/processed_data.csv',
    index=False
)

print("Processed data saved")

# Time Series Split
split_index = int(len(df) * 0.8)

train = df[:split_index]
valid = df[split_index:]

results = {}

# Train Models
results['ARIMA'] = train_arima(
    train,
    valid
)

results['Prophet'] = train_prophet(
    train,
    valid
)

results['XGBoost'] = train_xgboost(
    train,
    valid
)

results['LSTM'] = train_lstm(
    train,
    valid
)

# Compare
metrics = compare_models(results)

print(metrics)

# Best Model
best_model = select_best(metrics)

print(f"Best Model: {best_model}")


import shutil

# Copy XGBoost model as best model
shutil.copy(
    'models/xgboost/xgboost.pkl',
    'models/best_model.pkl'
)

print("best_model.pkl created")