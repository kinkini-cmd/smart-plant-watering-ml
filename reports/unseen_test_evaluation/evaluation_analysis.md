# Unseen Test Evaluation Analysis

## Summary
- n=1000, accuracy 0.583, precision 0.531, recall 0.890, F1 0.665, specificity 0.316, ROC-AUC 0.808.
- TP=414, TN=169, FP=366, FN=51.
- Model over-predicts watering (780 predicted positives vs 465 actual), high FPR 0.684.

## Error analysis
- False positives dominate (366). Likely sensor distributions in unseen data differ from training; model threshold 0.5 not well calibrated for this set.
- False negatives few (51), recall high.
- Plant types: rose best (0.654), chili worst (0.545). Soil: clay worst (0.500). Growth stages similar (~0.57-0.62). Lines: A best (0.630).

## Comparison with existing test
Existing: acc 0.939, F1 0.939, TP 932, FP 54, FN 68, TN 946.
Unseen: acc 0.583, F1 0.665, TP 414, FP 366, FN 51, TN 169.
Large degradation; possible distribution shift / overfitting to synthetic training data. Original model not retrained or modified.

## Limitations
- Unseen set may have different feature distributions (data_origin column present).
- Threshold 0.5 used as configured.
- No preprocessing refit.
