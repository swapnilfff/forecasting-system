from prophet import Prophet
from sklearn.metrics import mean_absolute_error
import joblib

def train_prophet(train, valid):

    prophet_train = train[['Date', 'Total']]
    prophet_train.columns = ['ds', 'y']

    model = Prophet()

    model.fit(prophet_train)

    future = model.make_future_dataframe(
        periods=len(valid)
    )

    forecast = model.predict(future)

    preds = forecast['yhat'].tail(
        len(valid)
    ).values

    mae = mean_absolute_error(
        valid['Total'],
        preds
    )

    joblib.dump(
        model,
        'models/prophet/prophet.pkl'
    )

    return mae