import sys
sys.path.insert(0, 'src')

import numpy as np
import pandas as pd
from smart_watering import train
from smart_watering.data.load import load_labeled, TARGET, FEATURES
from smart_watering.data.clean import add_missing_indicator, impute_ec
from smart_watering.features import build_X, standardize


THRESHOLDS = (0.1, 0.25, 0.5, 0.75)
MIN_POSITIVES = 20


def show_group(name, key, y, probabilities, timestamps):
    frame = pd.DataFrame({
        'group': key,
        'y': np.asarray(y, dtype=int),
        'p': np.asarray(probabilities, dtype=float),
        'timestamp': pd.to_datetime(timestamps),
    })
    print(f'\n{name}:')
    for group, part in frame.groupby('group', dropna=False, sort=True):
        positives = int(part.y.sum())
        prefix = f'  {group!s}: rows={len(part)} positives={positives}'
        if positives < MIN_POSITIVES:
            print(prefix + ' metrics=insufficient')
            continue
        for threshold in THRESHOLDS:
            pred = part.p >= threshold
            tp = int((pred & (part.y == 1)).sum())
            fp = int((pred & (part.y == 0)).sum())
            alerts = int(pred.sum())
            precision = tp / alerts if alerts else 0.0
            recall = tp / positives if positives else 0.0
            print(f'{prefix} thr={threshold:.2f} alerts={alerts} FP={fp} TP={tp} '
                  f'precision={precision:.4f} recall={recall:.4f}')


def main():
    y, p_weighted, timestamps, devices, lines = train.run()
    df = pd.DataFrame({
        'y': np.asarray(y, dtype=int),
        'p_weighted': np.asarray(p_weighted, dtype=float),
        'timestamp': pd.to_datetime(timestamps),
        'device': devices,
        'line': lines,
    })
    # Reuse the same chronological training/validation boundaries as train.run().
    raw = add_missing_indicator(load_labeled())
    raw['timestamp'] = pd.to_datetime(raw['timestamp'])
    tr = raw[raw.timestamp <= pd.Timestamp('2024-09-23')].copy()
    va = raw[raw.timestamp >= pd.Timestamp('2025-05-31')].copy()
    tr, va, _ = impute_ec(tr, va)
    ytr = tr[TARGET].to_numpy().astype(int)
    trf = tr.drop(columns=[TARGET, 'next_valve_event', 'readings'], errors='ignore')
    vaf = va.drop(columns=[TARGET, 'next_valve_event', 'readings'], errors='ignore')
    Xtr, Xva = build_X(trf), build_X(vaf)
    Xtr, Xva, _, _ = standardize(Xtr, Xva)
    Xr, yr = train.resample_train(Xtr, ytr)
    w2, b2 = train.train_logistic(Xr, yr, class_weight=False)
    p_resampled = train.predict_proba(Xva, w2, b2)
    try:
        from imblearn.over_sampling import SMOTE
        Xs, ys = SMOTE(random_state=42, k_neighbors=min(5, int(ytr.sum()) - 1)).fit_resample(Xtr, ytr)
        ws, bs = train.train_logistic(Xs, ys, class_weight=False)
        p_smote = train.predict_proba(Xva, ws, bs)
        models = [('class-weighted', p_weighted), ('random-oversampled', p_resampled), ('SMOTE', p_smote)]
    except ImportError:
        print('SMOTE unavailable: install imbalanced-learn in the project environment to evaluate it.')
        models = [('class-weighted', p_weighted), ('random-oversampled', p_resampled)]
    print('Feature quality (training only):')
    print('  features:', FEATURES)
    print('  missing:', tr[FEATURES].isna().sum().to_dict())
    print('  constant:', [c for c in FEATURES if tr[c].nunique(dropna=False) <= 1])
    print('  duplicate feature columns:', [list(pair) for i, a in enumerate(FEATURES) for b in FEATURES[i+1:] if tr[a].equals(tr[b])])
    print('  EC validation missing:', int(va['electrical_conductivity'].isna().sum()), 'of', len(va),
          '(imputed using training median only)')
    print('  label counts train/validation:', int(tr[TARGET].sum()), int(va[TARGET].sum()))
    print('Validation rows:', len(df), 'positives:', int(df.y.sum()))
    for name, probs in models:
        print(f'\nMODEL {name} PR-AUC={train.metrics(df.y.to_numpy(), probs)['pr_auc']:.6f}')
        for threshold in THRESHOLDS:
            m = train.metrics(df.y.to_numpy(), probs, threshold)
            days = max((df.timestamp.max() - df.timestamp.min()).total_seconds() / 86400, 1 / 24)
            alerts_day = (m['confusion']['tp'] + m['confusion']['fp']) / days
            print(f"threshold={threshold:.2f} alerts/day={alerts_day:.1f} TP={m['confusion']['tp']} "
                  f"FP={m['confusion']['fp']} precision={m['precision']:.4f} "
                  f"recall={m['recall']:.4f} F1={m['f1']:.4f}")
        show_group(f'{name} by device', df.device, df.y, probs, df.timestamp)
        show_group(f'{name} by line', df.line, df.y, probs, df.timestamp)
        iso = df.timestamp.dt.isocalendar()
        show_group(f'{name} by ISO year-week', iso.year.astype(str) + '-W' + iso.week.astype(str).str.zfill(2),
                   df.y, probs, df.timestamp)


if __name__ == '__main__':
    main()
