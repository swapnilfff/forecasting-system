from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
import numpy as np

def create_sequences(data, seq_len=30):

    X = []
    y = []

    for i in range(seq_len, len(data)):
        X.append(data[i-seq_len:i])
        y.append(data[i])

    return np.array(X), np.array(y)

def train_lstm(train, valid):

    scaler = MinMaxScaler()

    # Scale train + valid
    train_scaled = scaler.fit_transform(
        train[['Total']]
    )

    valid_scaled = scaler.transform(
        valid[['Total']]
    )

    # Create sequences
    X_train, y_train = create_sequences(
        train_scaled
    )

    X_valid, y_valid = create_sequences(
        valid_scaled
    )

    # Reshape
    X_train = X_train.reshape(
        X_train.shape[0],
        X_train.shape[1],
        1
    )

    X_valid = X_valid.reshape(
        X_valid.shape[0],
        X_valid.shape[1],
        1
    )

    # Build model
    model = Sequential([
        LSTM(50, activation='relu'),
        Dense(1)
    ])

    model.compile(
        optimizer='adam',
        loss='mse'
    )

    # Train
    model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=32,
        verbose=1
    )

    # Predict
    preds = model.predict(X_valid)

    # Inverse scaling
    preds = scaler.inverse_transform(preds)
    y_valid = scaler.inverse_transform(y_valid)

    # MAE
    mae = mean_absolute_error(
        y_valid,
        preds
    )

    # Save model
    model.save(
        'models/lstm/lstm.keras'
    )

    return mae