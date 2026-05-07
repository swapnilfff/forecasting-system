from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error
import joblib
import numpy as np

def train_arima(train, valid):

    model = SARIMAX(
        train['Total'],
        order=(1,1,1),
        seasonal_order=(1,1,1,7)
    )

    result = model.fit()

    preds = result.forecast(
        steps=len(valid)
    )

    mae = mean_absolute_error(
        valid['Total'],
        preds
    )

    joblib.dump(
        result,
        'models/arima/arima.pkl'
    )

    return mae