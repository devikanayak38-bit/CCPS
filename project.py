import numpy as np
import pandas as pd

n = 2000

3 * np.random.randn(n)

# Features
study_hours = np.random.randint(1, 10, n)
attendance = np.random.randint(40, 100, n)
sleep_hours = np.random.randint(4, 10, n)
previous_score = np.random.randint(30, 100, n)
assignments_completed = np.random.randint(0, 10, n)
internet_usage = np.random.randint(1, 8, n)

# Create target with realistic logic + noise
score = (
    0.3 * study_hours +
    0.02 * attendance +
    0.3 * (previous_score / 10) +
    0.2 * assignments_completed -
    0.2 * internet_usage +
    0.1 * sleep_hours +
    np.random.randn(n)  # noise
)

passed = (score > 6.5).astype(int)

# Create DataFrame
data = pd.DataFrame({
    "study_hours": study_hours,
    "attendance": attendance,
    "sleep_hours": sleep_hours,
    "previous_score": previous_score,
    "assignments_completed": assignments_completed,
    "internet_usage": internet_usage,
    "passed": passed
})

# Save dataset
data.to_csv("student_performance.csv", index=False)

print("Dataset created successfully!")
print(data.head())