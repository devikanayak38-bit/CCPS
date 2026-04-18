# =========================
# 1. Import Libraries
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn . linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import accuracy_score

# =========================
# 2. Load Dataset
# =========================

data = pd.read_csv("student_performance.csv")

X = data.drop("passed", axis=1)
y = data["passed"]

# =========================
# 3. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 4. Train Base Model
# =========================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predictions BEFORE calibration
y_prob_before = model.predict_proba(X_test)[:, 1]
y_pred_before = model.predict(X_test)

# =========================
# 5. Apply Calibration
# =========================
cal_model = CalibratedClassifierCV(model, method='isotonic', cv=5)
cal_model.fit(X_train, y_train)

# Predictions AFTER calibration
y_prob_after = cal_model.predict_proba(X_test)[:, 1]
y_pred_after = cal_model.predict(X_test)

# =========================
# 6. Accuracy Comparison
# =========================
acc_before = accuracy_score(y_test, y_pred_before)
acc_after = accuracy_score(y_test, y_pred_after)

print("Accuracy Before Calibration:", acc_before)
print("Accuracy After Calibration:", acc_after)

# =========================
# 7. ECE Calculation
# =========================
def calculate_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0

    for i in range(n_bins):
        mask = (y_prob > bins[i]) & (y_prob <= bins[i+1])
        if np.sum(mask) > 0:
            acc = np.mean(y_true[mask] == (y_prob[mask] > 0.5))
            conf = np.mean(y_prob[mask])
            ece += np.abs(acc - conf) * np.sum(mask) / len(y_prob)

    return ece

ece_before = calculate_ece(y_test, y_prob_before)
ece_after = calculate_ece(y_test, y_prob_after)

print("ECE Before Calibration:", ece_before)
print("ECE After Calibration:", ece_after)

# =========================
# 8. Reliability Diagram
# =========================
prob_true_before, prob_pred_before = calibration_curve(y_test, y_prob_before, n_bins=5)
prob_true_after, prob_pred_after = calibration_curve(y_test, y_prob_after, n_bins=5)

plt.figure()
plt.plot(prob_pred_before, prob_true_before, marker='o', label='Before Calibration')
plt.plot(prob_pred_after, prob_true_after, marker='o', label='After Calibration')
plt.plot([0, 1], [0, 1], linestyle='--', label='Perfect Calibration')

plt.xlabel("Predicted Probability")
plt.ylabel("True Probability")
plt.title("Reliability Diagram")
plt.legend()
plt.show()