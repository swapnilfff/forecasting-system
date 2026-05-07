import shutil

def select_best(metrics):

    best_model = metrics.iloc[0]['Model']

    model_paths = {
        'ARIMA': 'models/arima/arima.pkl',
        'Prophet': 'models/prophet/prophet.pkl',
        'XGBoost': 'models/xgboost/xgboost.pkl'
    }

    if best_model != 'LSTM':

        shutil.copy(
            model_paths[best_model],
            'models/best_model.pkl'
        )

    return best_model