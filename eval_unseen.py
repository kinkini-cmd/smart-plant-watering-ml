import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, classification_report)
from pathlib import Path

BASE = Path(r"C:\Users\dimalsha\Desktop\smart-plant-watering-machinelearning - Copy\smart-plant-watering")
OUT = BASE / "reports" / "unseen_test_evaluation"
OUT.mkdir(parents=True, exist_ok=True)

cfg = json.load(open(BASE/"models"/"feature_config_v1.json"))
ALL_FEATURES = cfg["all_features"]
clf = joblib.load(BASE/"models"/"watering_classifier_v1.joblib")

df = pd.read_csv(r"C:\Users\dimalsha\Downloads\smart_plant_watering_unseen_test_1000.csv")

def add_time_features(d):
    d = d.copy()
    ts = pd.to_datetime(d["timestamp"])
    hour = ts.dt.hour + ts.dt.minute/60.0
    day = ts.dt.dayofyear
    d["hour_sin"] = np.sin(2*np.pi*hour/24.0)
    d["hour_cos"] = np.cos(2*np.pi*hour/24.0)
    d["doy_sin"] = np.sin(2*np.pi*day/365.25)
    d["doy_cos"] = np.cos(2*np.pi*day/365.25)
    return d

df = add_time_features(df)
X = df[ALL_FEATURES].copy()
y = df["watering_required"].astype(int).values

proba = clf.predict_proba(X)[:,1]
pred = (proba >= 0.5).astype(int)

acc = accuracy_score(y, pred)
prec = precision_score(y, pred, zero_division=0)
rec = recall_score(y, pred, zero_division=0)
f1 = f1_score(y, pred, zero_division=0)
cm = confusion_matrix(y, pred)
tn, fp, fn, tp = cm.ravel()
spec = tn/(tn+fp) if (tn+fp)>0 else 0.0
fpr = fp/(fp+tn) if (fp+tn)>0 else 0.0
fnr = fn/(fn+tp) if (fn+tp)>0 else 0.0
auc = roc_auc_score(y, proba)

summary = {
  "n_records": int(len(df)),
  "accuracy": float(acc), "precision": float(prec), "recall": float(rec),
  "f1": float(f1), "specificity": float(spec), "roc_auc": float(auc),
  "fpr": float(fpr), "fnr": float(fnr),
  "confusion_matrix": {"tp":int(tp),"tn":int(tn),"fp":int(fp),"fn":int(fn)},
  "class_distribution": {"0":int((y==0).sum()),"1":int((y==1).sum())},
  "pred_distribution": {"0":int((pred==0).sum()),"1":int((pred==1).sum())},
}
json.dump(summary, open(OUT/"evaluation_summary.json","w"), indent=2)

report = classification_report(y, pred, digits=4)
open(OUT/"classification_report.txt","w").write(report)

fig, ax = plt.subplots()
im = ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i,j], ha="center", va="center", color="black")
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(["Pred 0","Pred 1"]); ax.set_yticklabels(["Actual 0","Actual 1"])
ax.set_title("Confusion Matrix - Unseen Test (n=1000)")
plt.tight_layout()
fig.savefig(OUT/"confusion_matrix.png")
plt.close(fig)

out_df = df.copy()
out_df["actual"] = y
out_df["predicted"] = pred
out_df["probability"] = proba
out_df["correct"] = (y==pred)
out_df.to_csv(OUT/"prediction_results.csv", index=False)

fp_mask = (y==0)&(pred==1)
fn_mask = (y==1)&(pred==0)
df[fp_mask].assign(probability=proba[fp_mask], predicted=pred[fp_mask]).to_csv(OUT/"false_positive_records.csv", index=False)
df[fn_mask].assign(probability=proba[fn_mask], predicted=pred[fn_mask]).to_csv(OUT/"false_negative_records.csv", index=False)

print("SUMMARY", json.dumps(summary, indent=2))
print("FP count", int(fp), "FN count", int(fn))
for col in ["plant_type","soil_type","growth_stage","line"]:
    errs = pd.DataFrame({col: df[col], "correct": y==pred})
    print("\n"+col+" errors:")
    print(errs.groupby(col)["correct"].agg(["count","mean"]))
