import pandas as pd
from sklearn.preprocessing import StandardScaler

def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['MA_50'] = df['Close'].rolling(window=50).mean()
    df['MA_200'] = df['Close'].rolling(window=200).mean()
    return df

def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    df = df.copy()
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100.0 - (100.0 / (1.0 + rs))
    return df

def normalize_features(df: pd.DataFrame, features: list):
    scaler = StandardScaler()
    df = df.copy()
    df[features] = scaler.fit_transform(df[features])
    return df, scaler