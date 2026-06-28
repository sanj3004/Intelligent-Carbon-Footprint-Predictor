import os
import joblib
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Base directory of this file
BASE_DIR = os.path.dirname(__file__)

# Load datasets
X_train = joblib.load(os.path.join(BASE_DIR, "X_train.pkl"))
X_test = joblib.load(os.path.join(BASE_DIR, "X_test.pkl"))

y_train = joblib.load(os.path.join(BASE_DIR, "y_train.pkl"))
y_test = joblib.load(os.path.join(BASE_DIR, "y_test.pkl"))

# Create model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    n_jobs=-1
)

print("Training Model...")

model.fit(X_train, y_train)

print("Training Completed!")

# Predictions
predictions = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nModel Evaluation")
print("-" * 30)
print(f"MAE      : {mae:.3f}")
print(f"RMSE     : {rmse:.3f}")
print(f"R² Score : {r2:.4f}")

# Feature Importance
print("\nFeature Importance")
print("-" * 40)

for feature, importance in zip(X_train.columns, model.feature_importances_):
    print(f"{feature:<30} {importance:.4f}")

# Save model
joblib.dump(model, os.path.join(BASE_DIR, "carbon_model.pkl"))

print("\nModel Saved Successfully!")