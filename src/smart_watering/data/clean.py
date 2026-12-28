import numpy as np
import pandas as pd

def add_missing_indicator(df):
    df = df.copy()
    df["ec_missing"] = df["electrical_conductivity"].isna().astype(int)
    return df

def impute_ec(train_df, test_df):
    med = train_df["electrical_conductivity"].median()
    train = train_df.copy()
    test = test_df.copy()
    train["electrical_conductivity"] = train["electrical_conductivity"].fillna(med)
    test["electrical_conductivity"] = test["electrical_conductivity"].fillna(med)
    return train, test, float(med)
