import pandas as pd

def load_and_preprocess(filepath):

    # Read Excel
    df = pd.read_excel(filepath)

    # Remove unwanted unnamed columns
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

    # Print columns
    print(df.columns)

    # Convert Date
    df['Date'] = pd.to_datetime(df['Date'])

    # Sort
    df = df.sort_values(['State', 'Date'])

    # Fill missing values
    df['Total'] = (
        df.groupby('State')['Total']
        .transform(lambda x: x.ffill())
    )

    return df