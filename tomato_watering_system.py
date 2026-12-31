import json, threading, http.server, socketserver, urllib.parse
from pathlib import Path
import numpy as np, pandas as pd, joblib
import tkinter as tk
from tkinter import ttk, messagebox

BASE = Path(r"C:\Users\dimalsha\Desktop\smart-plant-watering-machinelearning - Copy\smart-plant-watering")
cfg = json.load(open(BASE/"models"/"feature_config_v1.json"))
ALL = cfg["all_features"]
clf = joblib.load(BASE/"models"/"watering_classifier_v1.joblib")
reg = joblib.load(BASE/"models"/"watering_regressor_v1.joblib")

RANGES = {"humidity":(0,100),"temperature":(-10,60),"electrical_conductivity":(0,5),
 "air_humidity":(0,100),"rainfall_mm":(0,500),"light_intensity_lux":(0,200000),
 "days_since_last_watering":(0,60)}

def make_features(d):
    ts = pd.Timestamp.now()
    hour = ts.hour + ts.minute/60.0
    day = ts.dayofyear
    row = {
      "humidity": float(d["humidity"]), "temperature": float(d["temperature"]),
      "electrical_conductivity": float(d["electrical_conductivity"]),
      "air_humidity": float(d["air_humidity"]), "rainfall_mm": float(d["rainfall_mm"]),
      "light_intensity_lux": float(d["light_intensity_lux"]),
      "days_since_last_watering": int(d["days_since_last_watering"]),
      "line": "L1", "plant_type": "tomato", "growth_stage": d["growth_stage"],
      "soil_type": d["soil_type"],
      "hour_sin": np.sin(2*np.pi*hour/24.0), "hour_cos": np.cos(2*np.pi*hour/24.0),
      "doy_sin": np.sin(2*np.pi*day/365.25), "doy_cos": np.cos(2*np.pi*day/365.25),
    }
    return pd.DataFrame([row])[ALL]

MAX_QTY = 500.0
def predict(d):
    for k,(lo,hi) in RANGES.items():
        v=float(d[k])
        if v<lo or v>hi: raise ValueError(f"{k} out of range [{lo},{hi}]")
    X=make_features(d)
    proba=float(clf.predict_proba(X)[0,1])
    watering = proba>=0.5
    if watering:
        pump="ON"
        qty=float(reg.predict(X)[0])
        if not np.isfinite(qty) or qty<0: qty=0.0
        qty=min(qty, MAX_QTY)
    else:
        pump="OFF"
        qty=0.0
    return {"plant_type":"tomato","watering_required":bool(watering),"pump_status":pump,
            "water_quantity_ml":round(qty,2),"prediction_probability":round(proba,4),"mode":"simulation"}

# HTTP API
class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path!="/predict": self.send_error(404); return
        n=int(self.headers.get("Content-Length",0))
        body=json.loads(self.rfile.read(n))
        try:
            res=predict(body)
            data=json.dumps(res).encode()
            self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",len(data)); self.end_headers(); self.wfile.write(data)
        except Exception as e:
            data=json.dumps({"error":str(e)}).encode()
            self.send_response(400); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",len(data)); self.end_headers(); self.wfile.write(data)
    def log_message(self,*a): pass

def run_server():
    socketserver.TCPServer.allow_reuse_address=True
    with socketserver.TCPServer(("127.0.0.1",8000),Handler) as httpd:
        httpd.serve_forever()

# Tkinter UI
root=tk.Tk(); root.title("Tomato Watering Predictor")
fields=["humidity","temperature","electrical_conductivity","air_humidity","rainfall_mm","light_intensity_lux","days_since_last_watering","soil_type","growth_stage"]
entries={}
frm=ttk.Frame(root,padding=10); frm.grid()
for i,f in enumerate(fields):
    ttk.Label(frm,text=f).grid(row=i,column=0,sticky="w")
    if f in ("soil_type",):
        e=ttk.Combobox(frm,values=["sandy","loamy","clay","silty"]); e.set("loamy")
    elif f=="growth_stage":
        e=ttk.Combobox(frm,values=["seedling","vegetative","flowering","fruiting"]); e.set("vegetative")
    else:
        e=ttk.Entry(frm)
    e.grid(row=i,column=1); entries[f]=e

out=tk.Text(root,height=10,width=60); out.grid(row=len(fields)+1,column=0,columnspan=2,padx=10,pady=10)

def on_predict():
    d={}
    for f,e in entries.items():
        d[f]=e.get()
    try:
        res=predict(d)
        out.delete("1.0","end")
        for k,v in res.items(): out.insert("end",f"{k}: {v}\n")
        for k,v in d.items(): out.insert("end",f"input {k}: {v}\n")
    except Exception as e:
        messagebox.showerror("Error",str(e))

ttk.Button(root,text="PREDICT",command=on_predict).grid(row=len(fields),column=0,columnspan=2,pady=5)
threading.Thread(target=run_server,daemon=True).start()
root.mainloop()
