"""Generate a small synthetic seismic dataset for testing the pipeline."""
import argparse
import numpy as np
import pandas as pd

def generate(n=2000, seed=42):
    rng = np.random.RandomState(seed)
    # features that mimic seismic sensors: amplitude, frequency, energy, rms, kurtosis
    t = np.arange(n)
    amplitude = np.abs(np.sin(0.01*t) + 0.1*rng.randn(n)) * (1 + 0.5*rng.randn(n))
    frequency = np.abs(5 + 0.5*np.sin(0.005*t) + 0.2*rng.randn(n))
    energy = np.abs(50 + 5*np.sin(0.02*t) + 10*rng.randn(n))
    rms = np.abs(0.1 + 0.01*rng.randn(n) + 0.01*np.sin(0.03*t))
    kurtosis = np.abs(3 + 0.5*rng.randn(n))
    # create a sparse 'rockburst' label: 0 = no event, 1 = rockburst
    prob = 0.01 + 0.01*(energy > 60) + 0.02*(amplitude > amplitude.mean() + amplitude.std()*1.5)
    prob = np.clip(prob, 0, 0.5)
    label = (rng.rand(n) < prob).astype(int)
    df = pd.DataFrame({
        'timestamp': pd.date_range('2022-05-01', periods=n, freq='H'),
        'amplitude': amplitude,
        'frequency': frequency,
        'energy': energy,
        'rms': rms,
        'kurtosis': kurtosis,
        'label': label
    })
    return df

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data/raw/seismic.csv')
    parser.add_argument('--n', type=int, default=2000)
    args = parser.parse_args()
    df = generate(n=args.n)
    df.to_csv(args.out, index=False)
    print('Saved', args.out)
