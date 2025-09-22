"""Script to train Random Forest on seismic data."""
import argparse
from data_loader import load_seismic_csv
from preprocessing import create_features, scale_features
from models.rf_model import train_rf

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', default='models/rf_model.joblib')
    args = parser.parse_args()

    df = load_seismic_csv(args.data)
    df = create_features(df)
    feature_cols = ['amplitude','frequency','energy','rms','kurtosis','amp_mean_3','energy_mean_6','rms_std_5']
    df_scaled, scaler = scale_features(df, feature_cols, scaler_path='models/scaler.joblib')
    train_rf(df_scaled, feature_cols, out_path=args.out)
