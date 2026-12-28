import numpy as np
import pandas as pd
from .data.load import FEATURES, assert_no_leakage

def build_X(df):
    assert_no_leakage(df.columns)
    X = df[FEATURES + ["ec_missing"]].astype(float).to_numpy()
    return X

def standardize(train_X, test_X):
    mu = train_X.mean(axis=0)
    sd = train_X.std(axis=0)
    sd[sd==0] = 1
    return (train_X-mu)/sd, (test_X-mu)/sd, mu, sd
