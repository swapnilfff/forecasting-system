import pandas as pd

def compare_models(results):

    metrics = pd.DataFrame({
        'Model': list(results.keys()),
        'MAE': list(results.values())
    })

    metrics = metrics.sort_values(
        by='MAE'
    )

    metrics.to_csv(
        'outputs/metrics.csv',
        index=False
    )

    return metrics