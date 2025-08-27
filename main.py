import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_preprocessing import load_data, check_missing_values, check_duplicates, basic_info
from src.feature_engineering import add_moving_averages, add_rsi, normalize_features
from src.modeling import create_sequences, build_lstm, build_gru
from src.evaluation import evaluate_model

def main():
    # 1) Load dataset
    df = load_data("data/stock_data.csv")

    # Optional: ensure correct sort by date if present
    if 'Date' in df.columns:
        try:
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values('Date').reset_index(drop=True)
        except Exception:
            pass

    # 2) Basic checks
    print('Missing values per column:\n', check_missing_values(df))
    print('Duplicate rows:', check_duplicates(df))
    print('Info:', basic_info(df))

    # 3) Feature engineering
    df = add_moving_averages(df)
    df = add_rsi(df)

    # Drop initial NA rows introduced by rolling computations
    df = df.dropna(subset=['MA_50', 'MA_200', 'RSI']).reset_index(drop=True)

    # 4) Normalize features
    df, scaler = normalize_features(df, ['Close', 'MA_50', 'MA_200', 'RSI'])

    # 5) Build sequences using normalized close
    seq_length = 60
    close_values = df['Close'].values.reshape(-1, 1)
    X, y = create_sequences(close_values, seq_length)

    # 6) Train-test split (chronological)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    # 7) Train models
    print("\nTraining LSTM...")
    lstm_model = build_lstm(seq_length)
    lstm_model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=1)
    lstm_pred = lstm_model.predict(X_test)
    lstm_results = evaluate_model(y_test, lstm_pred)
    print("LSTM Results:", lstm_results)

    print("\nTraining GRU...")
    gru_model = build_gru(seq_length)
    gru_model.fit(X_train, y_train, epochs=10, batch_size=32, verbose=1)
    gru_pred = gru_model.predict(X_test)
    gru_results = evaluate_model(y_test, gru_pred)
    print("GRU Results:", gru_results)

    # 8) Simple future forecasting using last test window with the better model (by RMSE)
    best_model = lstm_model if lstm_results['RMSE'] <= gru_results['RMSE'] else gru_model
    last_sequence = X_test[-1:last_len] if (last_len := 1) else None  # keep shape (1, seq, 1)
    # but we actually need X_test[-1:] (cleaner)
    last_sequence = X_test[-1:].copy()
    future_steps = 10
    future_preds = []
    for _ in range(future_steps):
        next_pred = best_model.predict(last_sequence)
        future_preds.append(next_pred[0, 0])
        last_sequence = np.roll(last_sequence, -1, axis=1)
        last_sequence[0, -1, 0] = next_pred[0, 0]

    future_preds = np.array(future_preds)
    print("\nFuture (normalized) predictions for Close:", future_preds)

if __name__ == "__main__":
    main()