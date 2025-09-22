"""Evaluate RF and LSTM models and produce basic plots and reports."""
import argparse
import joblib
import matplotlib.pyplot as plt
from data_loader import load_seismic_csv
from preprocessing import create_features, scale_features, make_sequences
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from models.lstm_model import RockBurstLSTM
import os
import seaborn as sns

def eval_rf(clf, df, feature_cols):
    X = df[feature_cols].values
    y = df['label'].values
    preds = clf.predict(X)
    print('RF accuracy:', accuracy_score(y, preds))
    print(classification_report(y, preds))
    cm = confusion_matrix(y, preds)
    return cm, y, preds

def eval_lstm(model, df, feature_cols, seq_len, device):
    X, y = make_sequences(df, feature_cols, seq_len=seq_len)
    X = torch.tensor(X).float().to(device)
    model.to(device)
    model.eval()
    with torch.no_grad():
        p = model(X).cpu().numpy()
    preds = (p > 0.5).astype(int)
    print('LSTM accuracy (sequence test):', accuracy_score(y, preds))
    print(classification_report(y, preds))
    cm = confusion_matrix(y, preds)
    return cm, y, preds

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--rf', required=False)
    parser.add_argument('--lstm', required=False)
    parser.add_argument('--seq', type=int, default=24)
    parser.add_argument('--out', default='results')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = load_seismic_csv(args.data)
    df = create_features(df)
    feature_cols = ['amplitude','frequency','energy','rms','kurtosis','amp_mean_3','energy_mean_6','rms_std_5']
    df_scaled, scaler = scale_features(df, feature_cols, scaler_path=None)

    if args.rf:
        clf = joblib.load(args.rf)
        cm, y, preds = eval_rf(clf, df_scaled, feature_cols)
        plt.figure(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt='d')
        plt.title('RF Confusion Matrix')
        plt.savefig(os.path.join(args.out, 'rf_cm.png'))
        plt.close()
    if args.lstm:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = RockBurstLSTM(input_size=len(feature_cols))
        model.load_state_dict(torch.load(args.lstm, map_location=device))
        cm, y, preds = eval_lstm(model, df_scaled, feature_cols, seq_len=args.seq, device=device)
        plt.figure(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt='d')
        plt.title('LSTM Confusion Matrix')
        plt.savefig(os.path.join(args.out, 'lstm_cm.png'))
        plt.close()

    print('Saved evaluation plots to', args.out)
