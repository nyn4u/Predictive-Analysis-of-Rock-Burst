"""Preprocessing utilities: scaling, feature creation, and LSTM sequence creation."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

def create_features(df):
    df2 = df.copy()
    # rolling features
    df2['amp_mean_3'] = df2['amplitude'].rolling(3, min_periods=1).mean()
    df2['energy_mean_6'] = df2['energy'].rolling(6, min_periods=1).mean()
    df2['rms_std_5'] = df2['rms'].rolling(5, min_periods=1).std().fillna(0)
    df2.fillna(method='bfill', inplace=True)
    return df2

def scale_features(df, feature_cols, scaler_path=None):
    scaler = StandardScaler()
    X = df[feature_cols].values
    Xs = scaler.fit_transform(X)
    if scaler_path:
        joblib.dump(scaler, scaler_path)
    df_scaled = df.copy()
    df_scaled[feature_cols] = Xs
    return df_scaled, scaler

def make_sequences(df, feature_cols, seq_len=24):
    """Create sequences for LSTM. Returns X (num_samples, seq_len, num_features) and y (num_samples,)."""
    arr = df[feature_cols].values
    labels = df['label'].values
    n = len(df)
    X, y = [], []
    for i in range(seq_len, n):
        X.append(arr[i-seq_len:i])
        y.append(labels[i])
    X = np.stack(X).astype(float)
    y = np.array(y).astype(int)
    return X, y
