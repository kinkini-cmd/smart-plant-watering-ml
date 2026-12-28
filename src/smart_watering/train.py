import numpy as np
import pandas as pd
from .data.load import load_labeled, TARGET
from .data.clean import add_missing_indicator, impute_ec
from .features import build_X, standardize

def sigmoid(z): return 1/(1+np.exp(-z))

def train_logistic(X, y, epochs=200, lr=0.1, class_weight=True):
    n, d = X.shape
    w = np.zeros(d); b = 0.0
    w_pos = (len(y)-y.sum())/y.sum() if (class_weight and y.sum()>0) else 1.0
    sample_w = np.where(y==1, w_pos, 1.0)
    for _ in range(epochs):
        z = X@w + b
        p = sigmoid(z)
        grad = (sample_w*(p-y)) @ X / n
        gb = (sample_w*(p-y)).mean()
        w -= lr*grad; b -= lr*gb
    return w, b

def resample_train(X, y, seed=42):
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y==1)[0]
    neg_idx = np.where(y==0)[0]
    over = rng.choice(pos_idx, size=len(neg_idx)-len(pos_idx), replace=True)
    idx = np.concatenate([neg_idx, pos_idx, over])
    rng.shuffle(idx)
    return X[idx], y[idx]

def predict_proba(X, w, b):
    return sigmoid(X@w + b)

def metrics(y, p, thr=0.5):
    pred = (p>=thr).astype(int)
    tp = int(((pred==1)&(y==1)).sum())
    fp = int(((pred==1)&(y==0)).sum())
    fn = int(((pred==0)&(y==1)).sum())
    tn = int(((pred==0)&(y==0)).sum())
    prec = tp/(tp+fp) if tp+fp else 0.0
    rec = tp/(tp+fn) if tp+fn else 0.0
    f1 = 2*prec*rec/(prec+rec) if prec+rec else 0.0
    order = np.argsort(-p)
    y_sorted = y[order]
    tp_cum = np.cumsum(y_sorted)
    prec_curve = tp_cum/(np.arange(len(y))+1)
    ap = (prec_curve*y_sorted).sum()/y.sum() if y.sum() else 0.0
    return {"precision":prec,"recall":rec,"f1":f1,"pr_auc":float(ap),
            "confusion":{"tp":tp,"fp":fp,"fn":fn,"tn":tn},
            "counts":{"pos":int(y.sum()),"neg":int((y==0).sum())}}

def best_threshold(y, p):
    best=None
    for i in range(1,100):
        thr=i/100
        m=metrics(y,p,thr)
        if best is None or m["f1"]>best[1]["f1"]:
            best=(thr,m)
    return best[0]

def run():
    df = load_labeled()
    df = add_missing_indicator(df)
    df["timestamp"]=pd.to_datetime(df["timestamp"])
    tr = df[df["timestamp"]<=pd.Timestamp("2024-09-23")].copy()
    va = df[df["timestamp"]>=pd.Timestamp("2025-05-31")].copy()
    tr, va, med = impute_ec(tr, va)
    ytr = tr[TARGET].to_numpy().astype(int)
    yva = va[TARGET].to_numpy().astype(int)
    trf = tr.drop(columns=[TARGET,"next_valve_event","readings"], errors="ignore")
    vaf = va.drop(columns=[TARGET,"next_valve_event","readings"], errors="ignore")
    Xtr = build_X(trf); Xva = build_X(vaf)
    Xtr, Xva, mu, sd = standardize(Xtr, Xva)
    # model 1
    w1,b1 = train_logistic(Xtr, ytr, class_weight=True)
    pva1 = predict_proba(Xva, w1, b1)
    thr1 = best_threshold(yva, pva1)
    print("class-weighted threshold", thr1, "train pos", int(ytr.sum()), "val pos", int(yva.sum()))
    print("class-weighted val", metrics(yva, pva1, thr1))
    # model 2
    Xr, yr = resample_train(Xtr, ytr)
    w2,b2 = train_logistic(Xr, yr, class_weight=False)
    pva2 = predict_proba(Xva, w2, b2)
    thr2 = best_threshold(yva, pva2)
    print("resampled threshold", thr2)
    print("resampled val", metrics(yva, pva2, thr2))
    print("imputation median EC", med)
    return yva, pva1, va["timestamp"].to_numpy(), va["generated_by"].to_numpy(), va["line"].to_numpy()
