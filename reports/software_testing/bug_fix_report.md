# Bug Fix Report: Water Quantity and Pump Decision Logic

## Bug
When watering_required=false, water_quantity_ml was non-zero (regressor ran unconditionally).

## Fix
predict() now runs regression only if watering_required true; clamps negatives and caps at 500ml; sets 0 otherwise. Invalid inputs raise before prediction; pump defaults OFF.

## Test results
- 55 scenarios: all OK.
- API: 5/5 passed; valid response now water_quantity_ml=0.0 when not watering.
- Reliability: 100/100 passed.
- Invariant holds: watering_required=false => pump OFF, qty 0.
