import pandas as pd

TARGET = "valve_opens_next_30min"
LEAKAGE_COLS = {"next_valve_event", "readings", TARGET}
FEATURES = ["electrical_conductivity", "humidity", "temperature", "source_year"]
BASE = "data/processed/soil_features_labeled.csv"

def load_labeled(path=BASE):
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"target column {TARGET!r} missing; cannot train")
    # candidate/feature files lack target -> fail clearly
    return df

def assert_no_leakage(cols):
    bad = set(cols) & LEAKAGE_COLS
    if bad:
        raise ValueError(f"leakage columns in features: {sorted(bad)}")
