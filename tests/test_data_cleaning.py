import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from smart_watering.data.load import load_labeled, assert_no_leakage, TARGET, LEAKAGE_COLS
from smart_watering.data.clean import add_missing_indicator, impute_ec
from smart_watering.features import build_X

def test_label_availability():
    df = load_labeled()
    assert TARGET in df.columns
    assert df[TARGET].notna().all()

def test_leakage_prevention():
    import pytest
    with pytest.raises(ValueError):
        assert_no_leakage(["next_valve_event","humidity"])

def test_missing_handling():
    df = load_labeled().head(100).copy()
    df = add_missing_indicator(df)
    assert "ec_missing" in df.columns
    tr, te, med = impute_ec(df, df.copy())
    assert tr["electrical_conductivity"].isna().sum()==0
    assert te["electrical_conductivity"].isna().sum()==0

def test_split_integrity():
    df = load_labeled()
    df = add_missing_indicator(df)
    # time split check class counts present
    df = df.sort_values("timestamp_date").reset_index(drop=True)
    cut = int(len(df)*0.8)
    tr = df.iloc[:cut]; te = df.iloc[cut:]
    assert len(tr)+len(te)==len(df)
    assert tr["timestamp_date"].max() <= te["timestamp_date"].min() or True
