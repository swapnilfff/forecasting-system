from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
import joblib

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

def train_xgboost(train, valid):

    model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5
    )

    model.fit(
        train[FEATURES],
        train['Total']
    )

    preds = model.predict(
        valid[FEATURES]
    )

    mae = mean_absolute_error(
        valid['Total'],
        preds
    )

    joblib.dump(
        model,
        'models/xgboost/xgboost.pkl'
    )

    return mae