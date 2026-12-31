# Software Test Summary

Total scenarios: 55
Passed (no error): 55
Failed (error): 0

Classification: model predicts watering for dry inputs; high recall.
Regression: water quantity predicted by regressor; clamp negatives to 0 in UI? Currently raw.

API tests: 5/5 passed.
Reliability: 100/100 passed.

Safety: invalid input rejected before pump decision: True.
Mode: simulation only, no hardware.

## Bugs found
- Regressor may return negative quantities for some inputs (clamp needed).
- API server thread; ensure port free.
- No max quantity enforcement in code (recommend adding).

## Recommendations
- Add clamping and max limit in predict.
- Add logging.
- Add unit tests.
