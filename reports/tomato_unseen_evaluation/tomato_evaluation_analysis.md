# Tomato-Only Unseen Evaluation

Tomato records: 233. Accuracy 0.6094, precision 0.5562, recall 0.8919, F1 0.6851, specificity 0.3525, ROC-AUC 0.8163. CM: TP=99, TN=43, FP=79, FN=12.

Model over-predicts watering (178 predicted positives vs 111 actual). False positives dominate; humidity higher in FP (51.7) vs FN (30.7). Sandy soil best (0.70), clay/silty worst (~0.51-0.52). Fruiting stage best (0.66). Model does not generalise well to unseen tomato data; large FPR. Original model not retrained.
