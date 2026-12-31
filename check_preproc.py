import joblib
import numpy as np
import pandas as pd
from pathlib import Path

proj = Path(r"C:\Users\dimalsha\Desktop\smart-plant-watering-machinelearning - Copy\smart-plant-watering")
model = joblib.load(proj / "models" / "watering_classifier_v1.joblib")
preprocessor = joblib.load(proj / "models" / "preprocessor_v1.joblib")

print("Model type:", type(model).__name__)
print("Preprocessor type:", type(preprocessor).__name__)

# Check preprocessor input features
if hasattr(preprocessor, 'n_features_in_'):
    print("Preprocessor n_features_in_:", preprocessor.n_features_in_)
if hasattr(preprocessor, 'transformers_'):
    for name, trans, cols in preprocessor.transformers_:
        print(f"  {name}: cols={cols}, n={len(cols)}")

# Build a test frame
X_sample = pd.DataFrame({
    "humidity": [40.0],
    "temperature": [25.0],
    "electrical_conductivity": [1.0],
    "air_humidity": [50.0],
    "rainfall_mm": [0.0],
    "light_intensity_lux": [10000.0],
    "days_since_last_watering": [2.0],
    "line": ["L1"],
    "plant_type": ["tomato"],
    "growth_stage": ["vegetative"],
    "soil_type": ["loamy"],
    "hour_sin": [0.0],
    "hour_cos": [1.0],
    "doy_sin": [0.0],
    "doy_cos": [1.0],
})
print("X_sample shape:", X_sample.shape)
print("X_sample columns:", list(X_sample.columns))

try:
    X_trans = preprocessor.transform(X_sample)
    print("Transformed shape:", X_trans.shape)
except Exception as e:
    print("Transform error:", e)
