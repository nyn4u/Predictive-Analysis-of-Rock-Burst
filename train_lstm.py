"""Script to train LSTM model."""
import argparse
import torch
from torch.utils.data import DataLoader, TensorDataset
from data_loader import load_seismic_csv
from preprocessing import create_features, scale_features, make_sequences
from models.lstm_model import RockBurstLSTM
import numpy as np
import os

def train(model, loader, opt, loss_fn, device):
    model.train()
    total_loss = 0.0
    for xb, yb in loader:
        xb = xb.to(device).float()
        yb = yb.to(device).float()
        opt.zero_grad()
        preds = model(xb)
        loss = loss_fn(preds, yb)
        loss.backward()
        opt.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(loader.dataset)

def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device).float()
            p = model(xb)
            ys.append(yb.numpy())
            ps.append((p.cpu().numpy() > 0.5).astype(int))
    ys = np.concatenate(ys)
    ps = np.concatenate(ps)
    return ys, ps

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', default='models/lstm.pth')
    parser.add_argument('--seq', type=int, default=24)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--bs', type=int, default=64)
    args = parser.parse_args()

    df = load_seismic_csv(args.data)
    df = create_features(df)
    feature_cols = ['amplitude','frequency','energy','rms','kurtosis','amp_mean_3','energy_mean_6','rms_std_5']
    df_scaled, scaler = scale_features(df, feature_cols, scaler_path='models/scaler_lstm.joblib')
    X, y = make_sequences(df_scaled, feature_cols, seq_len=args.seq)
    # split 70/15/15
    n = len(X)
    train_end = int(n*0.7)
    val_end = int(n*0.85)
    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RockBurstLSTM(input_size=X.shape[2]).to(device)
    loss_fn = torch.nn.BCELoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train).float())
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val).float())
    train_loader = DataLoader(train_ds, batch_size=args.bs, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.bs)

    best_loss = float('inf')
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    for epoch in range(1, args.epochs+1):
        tr_loss = train(model, train_loader, opt, loss_fn, device)
        ys, ps = evaluate(model, val_loader, device)
        val_loss = loss_fn(torch.tensor(ps).float(), torch.tensor(ys).float()).item()
        print(f'Epoch {epoch} | train_loss={tr_loss:.4f} val_loss_est={val_loss:.4f}')
        # naive saving
        torch.save(model.state_dict(), args.out)
    print('Saved LSTM to', args.out)
