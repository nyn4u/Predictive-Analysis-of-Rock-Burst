"""Load seismic CSV into pandas DataFrame and simple checks."""
import pandas as pd

def load_seismic_csv(path):
    df = pd.read_csv(path, parse_dates=['timestamp'])
    # basic checks
    expected_cols = {'timestamp', 'amplitude', 'frequency', 'energy', 'rms', 'kurtosis', 'label'}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}. Update data_loader or your CSV.")
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df
